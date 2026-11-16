
"""
SMARTPARKING AI
API: Predicción de ocupación mediante CNN.

POST /predict

Recibe una imagen codificada en Base64,
la valida y devuelve LIBRE u OCUPADO.

No entrena el modelo ni registra detecciones en SQL Server.
"""

import base64
import binascii
import io
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError

from ml_pipeline.modelos.cnn_puestos import ClasificadorPuestos


RAIZ = Path(__file__).resolve().parents[2]
RUTA_MODELO = RAIZ / "ml_pipeline" / "modelos" / "cnn_puestos.pt"

router = APIRouter(tags=["Predicción CNN"])

modelo_cnn = None


class SolicitudPrediccion(BaseModel):
    imagen_base64: str = Field(
        min_length=1,
        description="Imagen JPEG o PNG codificada en Base64"
    )


class RespuestaPrediccion(BaseModel):
    Estado: str
    ProbabilidadLibre: float
    ProbabilidadOcupado: float
    Confianza: float


def cargar_modelo_prediccion():
    """Carga una sola vez la CNN entrenada."""

    global modelo_cnn

    if not RUTA_MODELO.is_file():
        raise FileNotFoundError(
            f"No se encontró el modelo CNN: {RUTA_MODELO}"
        )

    checkpoint = torch.load(
        RUTA_MODELO,
        map_location="cpu",
        weights_only=True
    )

    modelo = ClasificadorPuestos()
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.eval()

    modelo_cnn = modelo


def preparar_imagen_base64(imagen_base64):
    """Aplica el preprocesamiento utilizado en inferir_puestos.py."""

    try:
        contenido = base64.b64decode(
            imagen_base64,
            validate=True
        )

        if len(contenido) > 10 * 1024 * 1024:
            raise ValueError("La imagen supera los 10 MB.")

        with Image.open(io.BytesIO(contenido)) as imagen:
            if imagen.format not in ("JPEG", "PNG"):
                raise ValueError("Solo se permiten imágenes JPEG o PNG.")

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

    except (binascii.Error, UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"Imagen inválida: {error}"
        )


@router.post("/predict", response_model=RespuestaPrediccion)
def predecir_ocupacion(solicitud: SolicitudPrediccion):
    """Clasifica una imagen utilizando la CNN entrenada."""

    if modelo_cnn is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo CNN no está disponible."
        )

    tensor = preparar_imagen_base64(
        solicitud.imagen_base64
    )

    with torch.inference_mode():
        salida = modelo_cnn(tensor)
        probabilidades = torch.softmax(salida, dim=1)[0]

    prob_libre = float(probabilidades[0].item())
    prob_ocupado = float(probabilidades[1].item())

    estado = (
        "LIBRE"
        if prob_libre >= prob_ocupado
        else "OCUPADO"
    )

    return {
        "Estado": estado,
        "ProbabilidadLibre": round(prob_libre, 4),
        "ProbabilidadOcupado": round(prob_ocupado, 4),
        "Confianza": round(max(prob_libre, prob_ocupado), 4)
    }
