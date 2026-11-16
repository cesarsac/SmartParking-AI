"""
SMARTPARKING AI - Diagnóstico y comparación visual de estabilización.

Estima el movimiento del fotograma inicial hacia otros fotogramas
mediante ORB + RANSAC y alinea el último fotograma con el inicial.
No modifica videos, polígonos ni pesos de la CNN.
"""

import json
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
RUTA_VIDEO = RAIZ / "datalake" / "videos" / "demo1.mp4"
RUTA_PUESTOS = RAIZ / "datalake" / "resultados" / "puestos_demo1.json"
RUTA_COMPARACION = RAIZ / "datalake" / "resultados" / "comparacion_estabilizacion_demo1.jpg"

NUMERO_MUESTRAS = 5
ANCHO_ANALISIS = 1280
ANCHO_PANEL = 1100


def preparar_imagen(fotograma):
    alto, ancho = fotograma.shape[:2]
    factor = min(1.0, ANCHO_ANALISIS / ancho)
    if factor < 1.0:
        fotograma = cv2.resize(
            fotograma,
            (round(ancho * factor), round(alto * factor)),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(fotograma, cv2.COLOR_BGR2GRAY), factor


def estimar_movimiento(referencia, actual):
    """Devuelve transformación referencia -> actual en resolución reducida."""
    orb = cv2.ORB_create(nfeatures=5000)
    puntos_ref, descriptores_ref = orb.detectAndCompute(referencia, None)
    puntos_act, descriptores_act = orb.detectAndCompute(actual, None)

    if descriptores_ref is None or descriptores_act is None:
        return None

    comparador = cv2.BFMatcher(cv2.NORM_HAMMING)
    pares = comparador.knnMatch(descriptores_ref, descriptores_act, k=2)
    coincidencias = [
        primero
        for par in pares
        if len(par) == 2
        for primero, segundo in [par]
        if primero.distance < 0.75 * segundo.distance
    ]
    if len(coincidencias) < 15:
        return None

    origen = np.float32([
        puntos_ref[m.queryIdx].pt for m in coincidencias
    ]).reshape(-1, 1, 2)
    destino = np.float32([
        puntos_act[m.trainIdx].pt for m in coincidencias
    ]).reshape(-1, 1, 2)

    matriz, mascara = cv2.estimateAffinePartial2D(
        origen, destino, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if matriz is None or mascara is None:
        return None
    validas = int(mascara.sum())
    if validas < 12:
        return None
    return {
        "matriz": matriz,
        "coincidencias": len(coincidencias),
        "validas": validas,
    }


def matriz_resolucion_original(matriz, factor):
    resultado = matriz.astype(np.float64).copy()
    resultado[:, 2] /= factor
    return resultado


def estabilizar_fotograma(fotograma, matriz_referencia_a_actual):
    """Aplica la inversa para devolver el fotograma al sistema inicial."""
    alto, ancho = fotograma.shape[:2]
    inversa = cv2.invertAffineTransform(matriz_referencia_a_actual)
    return cv2.warpAffine(
        fotograma,
        inversa,
        (ancho, alto),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(40, 40, 40),
    )


def cargar_puestos():
    with RUTA_PUESTOS.open("r", encoding="utf-8-sig") as archivo:
        datos = json.load(archivo)
    if datos.get("Video") != RUTA_VIDEO.name:
        raise ValueError(
            f"El JSON corresponde a {datos.get('Video')!r}, "
            f"no a {RUTA_VIDEO.name!r}."
        )
    puestos = datos.get("Puestos", [])
    if not puestos:
        raise RuntimeError("El JSON no contiene puestos configurados.")
    for indice, puesto in enumerate(puestos, start=1):
        if not isinstance(puesto, dict):
            raise ValueError(f"Puesto {indice}: se esperaba un objeto JSON.")
        codigo = puesto.get("Codigo", f"P{indice:03d}")
        coordenadas = puesto.get("Coordenadas")
        if coordenadas is None:
            raise ValueError(f"No se encontraron Coordenadas para {codigo}.")
        puntos = np.asarray(coordenadas)
        if puntos.shape != (4, 2) or not np.isfinite(puntos).all():
            raise ValueError(f"Coordenadas inválidas para {codigo}: {coordenadas}")
    return puestos


def dibujar_puestos(fotograma, puestos):
    imagen = fotograma.copy()
    for indice, puesto in enumerate(puestos, start=1):
        nombre = str(puesto.get("Codigo", f"P{indice:03d}"))
        coordenadas = np.rint(
            np.asarray(puesto["Coordenadas"], dtype=np.float64)
        ).astype(np.int32)
        cv2.polylines(imagen, [coordenadas], True, (0, 255, 0), 5)
        x, y = coordenadas[0]
        cv2.putText(
            imagen,
            nombre,
            (int(x), max(25, int(y) - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return imagen


def preparar_panel(imagen, titulo):
    alto, ancho = imagen.shape[:2]
    factor = ANCHO_PANEL / ancho
    imagen = cv2.resize(
        imagen,
        (ANCHO_PANEL, round(alto * factor)),
        interpolation=cv2.INTER_AREA,
    )
    margen = 55
    panel = np.full(
        (imagen.shape[0] + margen, imagen.shape[1], 3),
        245,
        dtype=np.uint8,
    )
    panel[margen:] = imagen
    cv2.putText(
        panel,
        titulo,
        (20, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    return panel


def leer_fotograma(video, numero):
    video.set(cv2.CAP_PROP_POS_FRAMES, int(numero))
    correcto, fotograma = video.read()
    if not correcto:
        raise RuntimeError(f"No se pudo leer el fotograma {numero}.")
    return fotograma


def diagnosticar_video():
    if not RUTA_VIDEO.is_file():
        raise FileNotFoundError(RUTA_VIDEO)
    if not RUTA_PUESTOS.is_file():
        raise FileNotFoundError(RUTA_PUESTOS)

    puestos = cargar_puestos()
    video = cv2.VideoCapture(str(RUTA_VIDEO))
    if not video.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {RUTA_VIDEO}")

    try:
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if total < 2:
            raise RuntimeError("Se requieren al menos dos fotogramas.")

        inicial = leer_fotograma(video, 0)
        referencia, factor = preparar_imagen(inicial)
        momentos = np.linspace(0, total - 1, NUMERO_MUESTRAS, dtype=int)

        print("\nSMARTPARKING AI - ESTABILIZACION")
        print("--------------------------------")
        print(f"Video: {RUTA_VIDEO.name}")
        print(f"Resolucion: {ancho} x {alto}")
        print(f"Fotogramas: {total}")
        print(f"Puestos configurados: {len(puestos)}")
        print("--------------------------------")

        ultimo = total - 1
        ultimo_fotograma = None
        ultima_matriz = None

        for numero in momentos:
            numero = int(numero)
            if numero == 0:
                print("Fotograma 000 | Referencia inicial")
                continue

            fotograma = leer_fotograma(video, numero)
            actual, _ = preparar_imagen(fotograma)
            resultado = estimar_movimiento(referencia, actual)
            if resultado is None:
                print(f"Fotograma {numero:03d} | Movimiento no estimado")
                continue

            matriz = matriz_resolucion_original(resultado["matriz"], factor)
            dx, dy = matriz[0, 2], matriz[1, 2]
            angulo = np.degrees(np.arctan2(matriz[1, 0], matriz[0, 0]))
            escala = np.hypot(matriz[0, 0], matriz[1, 0])
            print(
                f"Fotograma {numero:03d} | "
                f"dx={dx:+.2f}px | dy={dy:+.2f}px | "
                f"rotacion={angulo:+.4f}° | escala={escala:.5f} | "
                f"validas={resultado['validas']}/{resultado['coincidencias']}"
            )
            if numero == ultimo:
                ultimo_fotograma = fotograma
                ultima_matriz = matriz

        if ultimo_fotograma is None or ultima_matriz is None:
            raise RuntimeError(
                "No se pudo estimar el movimiento del último fotograma; "
                "no se generará una comparación sin estabilización válida."
            )

        estabilizado = estabilizar_fotograma(ultimo_fotograma, ultima_matriz)
        panel_original = preparar_panel(
            dibujar_puestos(ultimo_fotograma, puestos), "SIN ESTABILIZACION"
        )
        panel_estabilizado = preparar_panel(
            dibujar_puestos(estabilizado, puestos), "CON ESTABILIZACION"
        )
        comparacion = np.hstack((panel_original, panel_estabilizado))
        RUTA_COMPARACION.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(RUTA_COMPARACION), comparacion):
            raise RuntimeError("No se pudo guardar la imagen comparativa.")
        print("--------------------------------")
        print("Comparacion generada correctamente.")
        print(f"Archivo: {RUTA_COMPARACION}")
    finally:
        video.release()


if __name__ == "__main__":
    diagnosticar_video()
