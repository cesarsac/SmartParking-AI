
"""
SMARTPARKING AI
Módulo: Generación de dataset de evaluación estabilizado.

Objetivo:
Generar recortes de los puestos de demo1.mp4
corrigiendo previamente el movimiento de cámara.

- Reutiliza la estabilización existente.
- Mantiene los polígonos del fotograma inicial.
- Genera cinco momentos de evaluación.
- Reemplaza las imágenes y etiquetas anteriores.
- No modifica el dataset de entrenamiento.
- No modifica la CNN ni SQL Server.
"""

import csv
import json
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ml_pipeline.estabilizar_video import (
    preparar_imagen,
    estimar_movimiento,
    matriz_resolucion_original,
    estabilizar_fotograma,
)

from ml_pipeline.procesar_video_cnn import (
    INTERVALO_ESTABILIZACION_SEGUNDOS,
)


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_VIDEO = (
    RAIZ / "datalake" / "videos" / "demo1.mp4"
)

RUTA_JSON = (
    RAIZ / "datalake" / "resultados"
    / "puestos_demo1.json"
)

RUTA_DATASET = (
    RAIZ / "datalake" / "dataset_evaluacion_demo1"
)

RUTA_IMAGENES = RUTA_DATASET / "imagenes"
RUTA_CSV = RUTA_DATASET / "etiquetas.csv"

NUMERO_MOMENTOS = 5

COLUMNAS = [
    "Archivo",
    "Puesto",
    "Momento",
    "Fotograma",
    "TiempoSegundos",
    "Etiqueta",
]


# ============================================================
# FUNCIÓN 1: CARGAR CONFIGURACIÓN
# ============================================================

def cargar_configuracion():

    if not RUTA_VIDEO.is_file():
        raise FileNotFoundError(RUTA_VIDEO)

    if not RUTA_JSON.is_file():
        raise FileNotFoundError(RUTA_JSON)

    with RUTA_JSON.open(
        "r", encoding="utf-8-sig"
    ) as archivo:
        configuracion = json.load(archivo)

    if configuracion.get("Video") != RUTA_VIDEO.name:
        raise ValueError(
            "El JSON no corresponde a demo1.mp4."
        )

    puestos = configuracion.get("Puestos", [])

    if not puestos:
        raise ValueError(
            "No hay puestos configurados."
        )

    codigos = []

    for puesto in puestos:

        codigo = str(puesto["Codigo"])
        codigos.append(codigo)

        puntos = np.asarray(
            puesto["Coordenadas"],
            dtype=float,
        )

        if (
            puntos.shape != (4, 2)
            or not np.isfinite(puntos).all()
        ):
            raise ValueError(
                f"Coordenadas inválidas: {codigo}"
            )

    if len(codigos) != len(set(codigos)):
        raise ValueError(
            "Existen códigos de puestos duplicados."
        )

    return configuracion


# ============================================================
# FUNCIÓN 2: RECORTAR PUESTO
# ============================================================

def recortar_puesto(fotograma, coordenadas):
    """
    Recorta un puesto utilizando las coordenadas
    originales sobre el fotograma estabilizado.
    """

    alto, ancho = fotograma.shape[:2]

    puntos = np.rint(
        np.asarray(coordenadas, dtype=float)
    ).astype(np.int32)

    x, y, w, h = cv2.boundingRect(puntos)

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(ancho, x + w)
    y2 = min(alto, y + h)

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            "El puesto está fuera del fotograma."
        )

    return fotograma[y1:y2, x1:x2].copy()


# ============================================================
# FUNCIÓN 3: GUARDAR CSV
# ============================================================

def guardar_csv(registros, destino):

    with destino.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=COLUMNAS,
        )

        escritor.writeheader()
        escritor.writerows(registros)


# ============================================================
# FUNCIÓN 4: GENERAR DATASET ESTABILIZADO
# ============================================================

def generar_dataset_evaluacion():

    configuracion = cargar_configuracion()
    puestos = configuracion["Puestos"]

    video = cv2.VideoCapture(str(RUTA_VIDEO))

    if not video.isOpened():
        video.release()
        raise RuntimeError(
            "No se pudo abrir demo1.mp4."
        )

    carpeta_temporal = None

    try:

        total = int(
            video.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = float(
            video.get(cv2.CAP_PROP_FPS)
        )

        ancho = int(
            video.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        alto = int(
            video.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if total <= 0 or fps <= 0:
            raise ValueError(
                "El video tiene propiedades inválidas."
            )

        resolucion = configuracion["ResolucionOriginal"]

        if (ancho, alto) != (
            resolucion["Ancho"],
            resolucion["Alto"],
        ):
            raise ValueError(
                "La resolución del video no coincide "
                "con el JSON de puestos."
            )

        momentos = np.linspace(
            0,
            total - 1,
            min(NUMERO_MOMENTOS, total),
            dtype=int,
        ).tolist()

        momentos = sorted(set(momentos))
        momentos_por_fotograma = {
            numero: indice
            for indice, numero in enumerate(momentos, 1)
        }

        salto_estabilizacion = max(
            1,
            round(
                fps * INTERVALO_ESTABILIZACION_SEGUNDOS
            ),
        )

        print(
            "\nSMARTPARKING AI - DATASET EVALUACIÓN"
        )
        print("-------------------------------------")
        print(f"Video: {RUTA_VIDEO.name}")
        print(f"Puestos: {len(puestos)}")
        print(f"Momentos: {len(momentos)}")
        print(f"Fotogramas: {total}")
        print(f"FPS: {fps:.2f}")
        print(
            "Estabilización cada: "
            f"{INTERVALO_ESTABILIZACION_SEGUNDOS} s"
        )
        print("-------------------------------------")

        # Generar primero en una carpeta temporal.
        # El dataset anterior permanece intacto
        # hasta que finaliza la extracción.

        RUTA_DATASET.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        carpeta_temporal = Path(
            tempfile.mkdtemp(
                prefix="evaluacion_estabilizada_",
                dir=RUTA_DATASET.parent,
            )
        )

        imagenes_temporales = (
            carpeta_temporal / "imagenes"
        )
        imagenes_temporales.mkdir()

        registros = []

        referencia_gris = None
        factor_referencia = None
        ultima_matriz = None

        estimaciones_validas = 0
        estimaciones_fallidas = 0

        # Recorrer secuencialmente para reproducir
        # la lógica del procesamiento CNN.

        ultimo_momento = momentos[-1]

        for numero in range(ultimo_momento + 1):

            correcto, fotograma = video.read()

            if not correcto:
                raise RuntimeError(
                    f"No se pudo leer el fotograma {numero}."
                )

            if numero == 0:

                referencia_gris, factor_referencia = (
                    preparar_imagen(fotograma)
                )

            elif numero % salto_estabilizacion == 0:

                gris_actual, factor_actual = (
                    preparar_imagen(fotograma)
                )

                if abs(
                    factor_actual - factor_referencia
                ) > 1e-6:
                    raise ValueError(
                        "Cambió la escala de análisis."
                    )

                movimiento = estimar_movimiento(
                    referencia_gris,
                    gris_actual,
                )

                if movimiento is not None:

                    ultima_matriz = (
                        matriz_resolucion_original(
                            movimiento["matriz"],
                            factor_referencia,
                        )
                    )

                    estimaciones_validas += 1

                else:

                    estimaciones_fallidas += 1

                    print(
                        "Aviso: no se estimó movimiento "
                        f"en fotograma {numero}."
                    )

            # Solo generar imágenes en los
            # momentos seleccionados.

            if numero not in momentos_por_fotograma:
                continue

            indice_momento = (
                momentos_por_fotograma[numero]
            )

            # Aplicar la misma transformación
            # utilizada por procesar_video_cnn.py.

            if ultima_matriz is not None:

                fotograma = estabilizar_fotograma(
                    fotograma,
                    ultima_matriz,
                )

            elif numero != 0:

                raise RuntimeError(
                    "No existe una transformación válida "
                    f"para el fotograma {numero}. "
                    "No se generarán recortes desalineados."
                )

            print(
                f"\nMomento {indice_momento} | "
                f"Fotograma {numero} | "
                f"Tiempo {numero / fps:.2f}s"
            )

            for puesto in puestos:

                codigo = puesto["Codigo"]

                recorte = recortar_puesto(
                    fotograma,
                    puesto["Coordenadas"],
                )

                nombre = (
                    f"{codigo}_"
                    f"M{indice_momento:02d}_"
                    f"F{numero:06d}.jpg"
                )

                destino = (
                    imagenes_temporales / nombre
                )

                if not cv2.imwrite(
                    str(destino),
                    recorte,
                ):
                    raise IOError(
                        f"No se pudo guardar {nombre}"
                    )

                registros.append({
                    "Archivo": nombre,
                    "Puesto": codigo,
                    "Momento": indice_momento,
                    "Fotograma": numero,
                    "TiempoSegundos": round(
                        numero / fps, 2
                    ),
                    "Etiqueta": "",
                })

            print(
                f"Recortes generados: {len(puestos)}"
            )

        esperados = len(puestos) * len(momentos)

        if len(registros) != esperados:
            raise RuntimeError(
                f"Se esperaban {esperados} imágenes "
                f"y se generaron {len(registros)}."
            )

        guardar_csv(
            registros,
            carpeta_temporal / "etiquetas.csv",
        )

        # Reemplazar el dataset anterior solamente
        # después de generar todos los archivos.
        #
        # El directorio anterior se conserva
        # temporalmente para poder restaurarlo
        # si falla el reemplazo.

        respaldo_temporal = None

        if RUTA_DATASET.exists():

            respaldo_temporal = (
                RUTA_DATASET.with_name(
                    RUTA_DATASET.name + "_anterior_tmp"
                )
            )

            if respaldo_temporal.exists():
                raise FileExistsError(
                    "Existe un directorio temporal "
                    "de una ejecución anterior: "
                    f"{respaldo_temporal}. "
                    "Revisarlo antes de continuar."
                )

            RUTA_DATASET.rename(respaldo_temporal)

        try:

            carpeta_temporal.rename(RUTA_DATASET)
            carpeta_temporal = None

        except Exception:

            if respaldo_temporal is not None:
                respaldo_temporal.rename(RUTA_DATASET)

            raise

        if respaldo_temporal is not None:
            shutil.rmtree(respaldo_temporal)

        print("\n-------------------------------------")
        print("Dataset generado correctamente.")
        print(f"Imágenes: {len(registros)}")
        print(
            f"Transformaciones válidas: "
            f"{estimaciones_validas}"
        )
        print(
            f"Estimaciones fallidas: "
            f"{estimaciones_fallidas}"
        )
        print(f"CSV: {RUTA_CSV}")
        print("-------------------------------------")

        return registros

    finally:

        video.release()

        if (
            carpeta_temporal is not None
            and carpeta_temporal.exists()
        ):
            shutil.rmtree(carpeta_temporal)


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":
    generar_dataset_evaluacion()
