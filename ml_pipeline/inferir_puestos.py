
"""SmartParking AI: inferencia de ocupación mediante CNN entrenada."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml_pipeline.modelos.cnn_puestos import ClasificadorPuestos
import cv2

from ml_pipeline.generar_dataset import (
    cargar_puestos,
    recortar_puesto
)

RAIZ = Path(__file__).resolve().parents[1]
RUTA_MODELO = RAIZ / "ml_pipeline" / "modelos" / "cnn_puestos.pt"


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



def clasificar_fotograma(modelo, numero_fotograma=0):
    """Clasifica los 20 puestos de un fotograma del video."""

    configuracion = cargar_puestos()
    ruta_video = RAIZ / "datalake" / "videos" / "demo.mp4"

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

        video.set(cv2.CAP_PROP_POS_FRAMES, numero_fotograma)
        correcto, fotograma = video.read()

        if not correcto:
            raise RuntimeError(
                f"No se pudo leer el fotograma {numero_fotograma}."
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


def visualizar_fotograma(numero_fotograma, resultados):
    """Dibuja los estados detectados sobre el fotograma original."""

    configuracion = cargar_puestos()
    ruta_video = RAIZ / "datalake" / "videos" / "demo.mp4"

    video = cv2.VideoCapture(str(ruta_video))

    if not video.isOpened():
        video.release()
        raise RuntimeError("No se pudo abrir el video.")

    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, numero_fotograma)
        correcto, fotograma = video.read()

        if not correcto:
            raise RuntimeError("No se pudo leer el fotograma.")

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

    # Tensor de entrada: [20, 3, 96, 96]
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

    modelo, checkpoint = cargar_modelo()

    print("\nSMARTPARKING AI - INFERENCIA CNN")
    print("--------------------------------")
    print(f"Modelo: época {checkpoint['epoca']}")
    print(f"Loss validación: {checkpoint['loss_validacion']:.6f}")

    numero_fotograma = 424

    resultados = clasificar_fotograma(
        modelo,
        numero_fotograma=numero_fotograma
    )

    visualizar_fotograma(
    numero_fotograma,
    resultados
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

