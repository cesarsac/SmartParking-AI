
"""SmartParking AI: inferencia de ocupación mediante CNN entrenada."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml_pipeline.modelos.cnn_puestos import ClasificadorPuestos
import cv2

from ml_pipeline.generar_dataset import recortar_puesto

RAIZ = Path(__file__).resolve().parents[1]
RUTA_MODELO = RAIZ / "ml_pipeline" / "modelos" / "cnn_puestos.pt"


def obtener_rutas_video(nombre_video="demo.mp4"):
    """Resuelve un MP4 y su JSON asociado sin aceptar rutas externas."""
    nombre = Path(nombre_video).name
    if nombre != nombre_video or Path(nombre).suffix.lower() != ".mp4":
        raise ValueError("Indica el nombre de un archivo MP4 de datalake/videos.")

    ruta_video = RAIZ / "datalake" / "videos" / nombre
    ruta_json = RAIZ / "datalake" / "resultados" / f"puestos_{Path(nombre).stem}.json"

    if not ruta_video.is_file():
        raise FileNotFoundError(f"No existe el video: {ruta_video}")
    if not ruta_json.is_file():
        raise FileNotFoundError(f"No existe la configuración: {ruta_json}")

    return ruta_video, ruta_json


def cargar_configuracion_video(nombre_video="demo.mp4"):
    """Carga y verifica los puestos específicos del video seleccionado."""
    ruta_video, ruta_json = obtener_rutas_video(nombre_video)
    with ruta_json.open("r", encoding="utf-8-sig") as archivo:
        configuracion = json.load(archivo)

    if configuracion.get("Video") != nombre_video:
        raise ValueError(
            f"El JSON {ruta_json.name} no corresponde a {nombre_video}."
        )
    puestos = configuracion.get("Puestos")
    if not isinstance(puestos, list) or not puestos:
        raise ValueError("La configuración no contiene puestos válidos.")
    resolucion = configuracion.get("ResolucionOriginal", {})
    if not all(isinstance(resolucion.get(k), int) and resolucion[k] > 0
               for k in ("Ancho", "Alto")):
        raise ValueError("La resolución original del JSON no es válida.")
    return ruta_video, configuracion



def cargar_modelo():
    """Carga los pesos entrenados y prepara la CNN para inferencia."""

    if not RUTA_MODELO.is_file():
        raise FileNotFoundError(f"No existe el modelo: {RUTA_MODELO}")

    dispositivo = torch.device("cpu")

    checkpoint = torch.load(
        RUTA_MODELO,
        map_location=dispositivo,
        weights_only=True
    )

    modelo = ClasificadorPuestos().to(dispositivo)
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.eval()

    return modelo, checkpoint


def preparar_imagen(ruta_imagen):
    """Aplica el mismo preprocesamiento del entrenamiento."""

    with Image.open(ruta_imagen) as imagen:
        imagen = imagen.convert("RGB")
        imagen = imagen.resize((96, 96))

        datos = np.asarray(
            imagen,
            dtype=np.float32
        ).copy()

    tensor = torch.from_numpy(
        datos.transpose(2, 0, 1)
    ) / 255.0

    tensor = (tensor - 0.5) / 0.5

    return tensor.unsqueeze(0)


def clasificar_imagen(modelo, ruta_imagen):
    """Devuelve la clasificación y probabilidades estimadas."""

    tensor = preparar_imagen(ruta_imagen)

    with torch.no_grad():
        salidas = modelo(tensor)
        probabilidades = torch.softmax(salidas, dim=1)[0]

    indice = int(probabilidades.argmax().item())

    return {
        "Estado": "LIBRE" if indice == 0 else "OCUPADO",
        "ProbabilidadLibre": round(
            float(probabilidades[0].item()), 4
        ),
        "ProbabilidadOcupado": round(
            float(probabilidades[1].item()), 4
        )
    }



def estimar_transformacion_referencia(referencia, actual, escala=0.3333):
    """Estima una transformación afín de ACTUAL hacia REFERENCIA con ORB/RANSAC.

    Devuelve matriz 2x3 en píxeles originales, o None si no es fiable.
    """
    gris_ref = cv2.cvtColor(referencia, cv2.COLOR_BGR2GRAY)
    gris_act = cv2.cvtColor(actual, cv2.COLOR_BGR2GRAY)
    ancho = max(1, round(referencia.shape[1] * escala))
    alto = max(1, round(referencia.shape[0] * escala))
    tamano = (ancho, alto)
    gris_ref = cv2.resize(gris_ref, tamano, interpolation=cv2.INTER_AREA)
    gris_act = cv2.resize(gris_act, tamano, interpolation=cv2.INTER_AREA)

    orb = cv2.ORB_create(nfeatures=5000, fastThreshold=12)
    puntos_ref, desc_ref = orb.detectAndCompute(gris_ref, None)
    puntos_act, desc_act = orb.detectAndCompute(gris_act, None)
    if desc_ref is None or desc_act is None:
        return None

    pares = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_act, desc_ref, k=2)
    buenas = [a for par in pares if len(par) == 2
              for a, b in [par] if a.distance < 0.75 * b.distance]
    if len(buenas) < 20:
        return None

    origen = np.float32([puntos_act[m.queryIdx].pt for m in buenas]).reshape(-1, 1, 2)
    destino = np.float32([puntos_ref[m.trainIdx].pt for m in buenas]).reshape(-1, 1, 2)
    matriz, mascara = cv2.estimateAffinePartial2D(
        origen, destino, method=cv2.RANSAC,
        ransacReprojThreshold=3.0, maxIters=3000, confidence=0.99
    )
    if matriz is None or mascara is None or int(mascara.sum()) < 20:
        return None

    # Reescala la traslación al tamaño original; rotación y escala se conservan.
    matriz = matriz.astype(np.float64)
    matriz[0, 2] *= referencia.shape[1] / ancho
    matriz[1, 2] *= referencia.shape[0] / alto
    factor = float(np.hypot(matriz[0, 0], matriz[1, 0]))
    if not 0.95 <= factor <= 1.05:
        return None
    return matriz


def obtener_fotograma_alineado(video, numero_fotograma, estabilizar=True):
    """Lee un fotograma y, si procede, lo alinea con el fotograma cero."""
    video.set(cv2.CAP_PROP_POS_FRAMES, numero_fotograma)
    correcto, actual = video.read()
    if not correcto:
        raise RuntimeError(f"No se pudo leer el fotograma {numero_fotograma}.")

    if not estabilizar or numero_fotograma == 0:
        return actual

    video.set(cv2.CAP_PROP_POS_FRAMES, 0)
    correcto, referencia = video.read()
    if not correcto:
        raise RuntimeError("No se pudo leer el fotograma de referencia 0.")

    matriz = estimar_transformacion_referencia(referencia, actual)
    if matriz is None:
        raise RuntimeError(
            "No fue posible estimar una estabilización fiable para el "
            f"fotograma {numero_fotograma}. Prueba --sin-estabilizacion "
            "o revisa si cambió mucho la escena."
        )

    alto, ancho = actual.shape[:2]
    return cv2.warpAffine(
        actual, matriz, (ancho, alto),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )


def clasificar_fotograma(modelo, numero_fotograma=0, nombre_video="demo.mp4", estabilizar=True):
    """Clasifica los puestos de un fotograma del video seleccionado."""

    ruta_video, configuracion = cargar_configuracion_video(nombre_video)

    video = cv2.VideoCapture(str(ruta_video))

    if not video.isOpened():
        video.release()
        raise RuntimeError("No se pudo abrir el video.")

    try:
        ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        resolucion = configuracion["ResolucionOriginal"]

        if (ancho, alto) != (
            resolucion["Ancho"],
            resolucion["Alto"]
        ):
            raise ValueError(
                "La resolución del video no coincide con el JSON."
            )

        if not 0 <= numero_fotograma < total:
            raise ValueError(
                f"Fotograma fuera de rango: {numero_fotograma}"
            )

        fotograma = obtener_fotograma_alineado(
            video, numero_fotograma, estabilizar=estabilizar
        )

        resultados = []

        for puesto in configuracion["Puestos"]:
            recorte = recortar_puesto(
                fotograma,
                puesto["Coordenadas"]
            )

            # OpenCV utiliza BGR; PIL trabaja en RGB.
            imagen_rgb = cv2.cvtColor(
                recorte, cv2.COLOR_BGR2RGB
            )

            imagen = Image.fromarray(imagen_rgb)
            imagen = imagen.resize((96, 96))

            datos = np.asarray(
                imagen, dtype=np.float32
            ).copy()

            tensor = torch.from_numpy(
                datos.transpose(2, 0, 1)
            ) / 255.0

            tensor = ((tensor - 0.5) / 0.5).unsqueeze(0)

            with torch.no_grad():
                salida = modelo(tensor)
                probabilidades = torch.softmax(
                    salida, dim=1
                )[0]

            indice = int(probabilidades.argmax().item())

            resultados.append({
                "Puesto": puesto["Codigo"],
                "Estado": "LIBRE" if indice == 0 else "OCUPADO",
                "ProbabilidadLibre": round(
                    float(probabilidades[0].item()), 4
                ),
                "ProbabilidadOcupado": round(
                    float(probabilidades[1].item()), 4
                )
            })

        return resultados

    finally:
        video.release()


def visualizar_fotograma(numero_fotograma, resultados, nombre_video="demo.mp4", estabilizar=True):
    """Dibuja los estados detectados sobre el fotograma original."""

    ruta_video, configuracion = cargar_configuracion_video(nombre_video)

    video = cv2.VideoCapture(str(ruta_video))

    if not video.isOpened():
        video.release()
        raise RuntimeError("No se pudo abrir el video.")

    try:
        fotograma = obtener_fotograma_alineado(
            video, numero_fotograma, estabilizar=estabilizar
        )

    finally:
        video.release()

    por_codigo = {
        resultado["Puesto"]: resultado
        for resultado in resultados
    }

    for puesto in configuracion["Puestos"]:
        codigo = puesto["Codigo"]
        resultado = por_codigo[codigo]

        puntos = np.array(
            puesto["Coordenadas"],
            dtype=np.int32
        )

        estado = resultado["Estado"]

        # OpenCV utiliza colores BGR.
        color = (
            (0, 180, 0) if estado == "LIBRE"
            else (0, 0, 255)
        )

        # Contorno del puesto.
        cv2.polylines(
            fotograma,
            [puntos],
            isClosed=True,
            color=color,
            thickness=5
        )

        confianza = (
            resultado["ProbabilidadLibre"]
            if estado == "LIBRE"
            else resultado["ProbabilidadOcupado"]
        )

        texto = f"{codigo} {estado} {confianza:.1%}"

        x = int(puntos[:, 0].min())
        y = int(puntos[:, 1].min())

        cv2.putText(
            fotograma,
            texto,
            (x, max(30, y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA
        )

    # Reducimos únicamente la visualización.
    alto, ancho = fotograma.shape[:2]
    escala = min(1280 / ancho, 800 / alto, 1.0)

    vista = cv2.resize(
        fotograma,
        (
            int(ancho * escala),
            int(alto * escala)
        )
    )

    cv2.imshow(
        "SmartParking AI - Deteccion CNN",
        vista
    )

    print("\nPresiona cualquier tecla sobre la imagen para cerrar.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def clasificar_puestos_lote(modelo, fotograma, puestos):
    """
    Clasifica todos los puestos de un fotograma
    mediante una sola inferencia por lote.

    Reutiliza el fotograma que ya está en memoria.
    """

    tensores = []
    codigos = []

    for puesto in puestos:
        recorte = recortar_puesto(
            fotograma,
            puesto["Coordenadas"]
        )

        # Conversión BGR -> RGB, como en entrenamiento.
        imagen_rgb = cv2.cvtColor(
            recorte, cv2.COLOR_BGR2RGB
        )

        imagen = Image.fromarray(imagen_rgb)
        imagen = imagen.resize((96, 96))

        datos = np.asarray(
            imagen, dtype=np.float32
        ).copy()

        tensor = torch.from_numpy(
            datos.transpose(2, 0, 1)
        ) / 255.0

        tensor = (tensor - 0.5) / 0.5

        tensores.append(tensor)
        codigos.append(puesto["Codigo"])

    if not tensores:
        return []

    # Tensor de entrada: [cantidad_puestos, 3, 96, 96]
    lote = torch.stack(tensores, dim=0)

    modelo.eval()

    with torch.inference_mode():
        salidas = modelo(lote)
        probabilidades = torch.softmax(
            salidas, dim=1
        )

    resultados = []

    for indice, codigo in enumerate(codigos):
        prob_libre = float(
            probabilidades[indice, 0].item()
        )
        prob_ocupado = float(
            probabilidades[indice, 1].item()
        )

        estado = (
            "LIBRE"
            if prob_libre >= prob_ocupado
            else "OCUPADO"
        )

        confianza = (
            prob_libre
            if estado == "LIBRE"
            else prob_ocupado
        )

        resultados.append({
            "Puesto": codigo,
            "Estado": estado,
            "ProbabilidadLibre": round(prob_libre, 4),
            "ProbabilidadOcupado": round(prob_ocupado, 4),
            "Confianza": round(confianza, 4)
        })

    return resultados


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Inferencia CNN SmartParking AI")
    parser.add_argument("--video", default="demo.mp4", help="MP4 en datalake/videos")
    parser.add_argument("--fotograma", type=int, default=0, help="Número de fotograma")
    parser.add_argument(
        "--sin-estabilizacion", action="store_true",
        help="Desactiva la alineación de cámara para comparar resultados"
    )
    argumentos = parser.parse_args()

    modelo, checkpoint = cargar_modelo()

    print("\nSMARTPARKING AI - INFERENCIA CNN")
    print("--------------------------------")
    print(f"Modelo: época {checkpoint['epoca']}")
    print(f"Loss validación: {checkpoint['loss_validacion']:.6f}")

    numero_fotograma = argumentos.fotograma
    print(f"Video seleccionado: {argumentos.video}")
    estabilizar = not argumentos.sin_estabilizacion
    print(f"Estabilización: {'ACTIVADA' if estabilizar else 'DESACTIVADA'}")

    resultados = clasificar_fotograma(
        modelo,
        numero_fotograma=numero_fotograma,
        nombre_video=argumentos.video,
        estabilizar=estabilizar
    )

    visualizar_fotograma(
        numero_fotograma,
        resultados,
        nombre_video=argumentos.video,
        estabilizar=estabilizar
    )   



    print(f"\nFotograma analizado: {numero_fotograma}")
    print(f"Puestos analizados: {len(resultados)}")
    print("--------------------------------")
    print(f'{"Puesto":<10} {"Estado":<12} {"Confianza":>12}')
    print("--------------------------------")

    for resultado in resultados:
        estado = resultado["Estado"]

        confianza = (
            resultado["ProbabilidadLibre"]
            if estado == "LIBRE"
            else resultado["ProbabilidadOcupado"]
        )

        print(
            f'{resultado["Puesto"]:<10} '
            f'{estado:<12} '
            f'{confianza:>11.2%}'
        )

    libres = sum(
        r["Estado"] == "LIBRE" for r in resultados
    )
    ocupados = len(resultados) - libres

    print("--------------------------------")
    print(f"LIBRES: {libres}")
    print(f"OCUPADOS: {ocupados}")
    print(f"TOTAL: {len(resultados)}")

