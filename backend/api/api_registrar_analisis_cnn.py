
# ============================================================
# SMARTPARKING AI
# API: REGISTRO DE ANÁLISIS CNN
# Archivo: backend/api/api_registrar_analisis_cnn.py
# ============================================================

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from backend.base_datos.registrar_detecciones_sqlserver import (
    iniciar_ejecucion,
    finalizar_ejecucion,
    registrar_detecciones,
)


router = APIRouter(
    prefix="/api/analisis-cnn",
    tags=["Análisis CNN"]
)


# ============================================================
# MODELOS DE ENTRADA
# ============================================================

class SolicitudInicio(BaseModel):
    nombre_video: str = Field(min_length=1)


class DeteccionCNN(BaseModel):
    Puesto: str
    Estado: Literal["LIBRE", "OCUPADO"]
    Confianza: float | None = Field(default=None, ge=0, le=100)


class SolicitudDetecciones(BaseModel):
    resultados: list[DeteccionCNN]
    numero_fotograma: int = Field(ge=0)
    modelo_id: int = 1
    ejecucion_id: int = Field(gt=0)


class SolicitudFinalizacion(BaseModel):
    estado: Literal["FINALIZADO", "FALLIDO"]


# ============================================================
# ENDPOINT 1: INICIAR EJECUCIÓN
# POST /api/analisis-cnn/ejecuciones
# ============================================================

@router.post("/ejecuciones")
def crear_ejecucion(solicitud: SolicitudInicio):
    try:
        ejecucion_id = iniciar_ejecucion(
            solicitud.nombre_video
        )

        return {
            "ejecucion_id": ejecucion_id,
            "estado": "EN_PROCESO"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# ENDPOINT 2: REGISTRAR DETECCIONES
# POST /api/analisis-cnn/detecciones
# ============================================================

@router.post("/detecciones")
def guardar_detecciones(solicitud: SolicitudDetecciones):
    try:
        resultados = [
            deteccion.model_dump()
            for deteccion in solicitud.resultados
        ]

        cantidad = registrar_detecciones(
            resultados=resultados,
            numero_fotograma=solicitud.numero_fotograma,
            modelo_id=solicitud.modelo_id,
            ejecucion_id=solicitud.ejecucion_id
        )

        return {
            "ejecucion_id": solicitud.ejecucion_id,
            "detecciones_insertadas": cantidad
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# ENDPOINT 3: FINALIZAR EJECUCIÓN
# PATCH /api/analisis-cnn/ejecuciones/{ejecucion_id}
# ============================================================

@router.patch("/ejecuciones/{ejecucion_id}")
def cerrar_ejecucion(
    ejecucion_id: int,
    solicitud: SolicitudFinalizacion
):
    try:
        finalizar_ejecucion(
            ejecucion_id=ejecucion_id,
            estado=solicitud.estado
        )

        return {
            "ejecucion_id": ejecucion_id,
            "estado": solicitud.estado
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
