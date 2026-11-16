
"""
SMARTPARKING AI
Módulo: Consulta de modelos de inteligencia artificial.

Responsabilidades:
1. Consultar los modelos registrados en SQL Server.
2. Consultar las evaluaciones de cada modelo.
3. Mostrar Accuracy, Precision, Recall y F1-Score.
4. Consultar la pérdida de validación y matriz de confusión.

Este módulo no modifica SQL Server.
"""

import json

import pyodbc
from fastapi import APIRouter, HTTPException, Query

from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver,
)


router = APIRouter(
    prefix="/api/modelos",
    tags=["Modelos de IA"],
)


def convertir_registros(cursor):
    """Convierte los resultados de SQL Server en diccionarios."""
    columnas = [columna[0] for columna in cursor.description]

    return [
        dict(zip(columnas, fila))
        for fila in cursor.fetchall()
    ]


# ============================================================
# ENDPOINT 01: CONSULTAR MODELOS
# GET /api/modelos/
# ============================================================

@router.get("/", summary="Consultar modelos de IA")
def consultar_modelos():
    """Obtiene los modelos registrados en SmartParkingDB."""

    try:
        conexion = obtener_conexion_sqlserver()

        try:
            cursor = conexion.cursor()

            cursor.execute(
                """
                SELECT
                    ModeloID,
                    Nombre,
                    Version,
                    Arquitectura,
                    RutaModelo,
                    PrecisionModelo,
                    FechaEntrenamiento,
                    Activo
                FROM dbo.ModelosIA
                ORDER BY ModeloID DESC
                """
            )

            modelos = convertir_registros(cursor)

            return {
                "total": len(modelos),
                "modelos": modelos,
            }

        finally:
            conexion.close()

    except pyodbc.Error:
        raise HTTPException(
            status_code=503,
            detail="No fue posible consultar los modelos de IA.",
        )


# ============================================================
# ENDPOINT 02: CONSULTAR EVALUACIONES DE UN MODELO
# GET /api/modelos/{modelo_id}/evaluaciones
# ============================================================

@router.get(
    "/{modelo_id}/evaluaciones",
    summary="Consultar evaluaciones de un modelo",
)
def consultar_evaluaciones_modelo(
    modelo_id: int,
    limite: int = Query(default=50, ge=1, le=500),
):
    """Consulta las evaluaciones registradas de un modelo."""

    try:
        conexion = obtener_conexion_sqlserver()

        try:
            cursor = conexion.cursor()

            cursor.execute(
                """
                SELECT TOP (?)
                    EvaluacionID,
                    ModeloID,
                    FechaEvaluacion,
                    Dataset,
                    TipoEvaluacion,
                    TotalMuestras,
                    Accuracy,
                    Precision,
                    Recall,
                    F1Score,
                    LossValidacion,
                    MatrizConfusion,
                    Observaciones
                FROM dbo.EvaluacionesModelosIA
                WHERE ModeloID = ?
                ORDER BY FechaEvaluacion DESC, EvaluacionID DESC
                """,
                limite,
                modelo_id,
            )

            evaluaciones = convertir_registros(cursor)

            for evaluacion in evaluaciones:
                matriz = evaluacion.get("MatrizConfusion")

                if matriz:
                    try:
                        evaluacion["MatrizConfusion"] = json.loads(matriz)
                    except (json.JSONDecodeError, TypeError):
                        pass

            return {
                "modelo_id": modelo_id,
                "total": len(evaluaciones),
                "evaluaciones": evaluaciones,
            }

        finally:
            conexion.close()

    except pyodbc.Error:
        raise HTTPException(
            status_code=503,
            detail="No fue posible consultar las evaluaciones del modelo.",
        )
