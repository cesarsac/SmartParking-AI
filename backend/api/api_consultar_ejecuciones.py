
"""
SMARTPARKING AI
Módulo: Consulta de ejecuciones de análisis CNN.

Responsabilidades:
1. Consultar las ejecuciones de procesamiento.
2. Mostrar fechas de inicio y finalización.
3. Consultar el estado de cada ejecución.
4. Contabilizar las detecciones registradas.

Este módulo no modifica SQL Server.
"""

import pyodbc
from fastapi import APIRouter, HTTPException, Query

from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver,
)


router = APIRouter(
    prefix="/api/ejecuciones",
    tags=["Ejecuciones CNN"],
)


# ============================================================
# ENDPOINT 01: CONSULTAR EJECUCIONES
# GET /api/ejecuciones/
# ============================================================

@router.get("/", summary="Consultar ejecuciones CNN")
def consultar_ejecuciones(
    limite: int = Query(default=50, ge=1, le=500),
):
    """
    Obtiene las ejecuciones registradas y la cantidad
    de detecciones asociadas a cada una.
    """

    try:
        conexion = obtener_conexion_sqlserver()

        try:
            cursor = conexion.cursor()

            cursor.execute(
                """
                SELECT TOP (?)
                    e.EjecucionID,
                    e.NombreVideo,
                    e.FechaInicio,
                    e.FechaFin,
                    e.Estado,
                    COUNT(d.DeteccionID) AS TotalDetecciones
                FROM dbo.EjecucionesAnalisis AS e
                LEFT JOIN dbo.Detecciones AS d
                    ON d.EjecucionID = e.EjecucionID
                GROUP BY
                    e.EjecucionID,
                    e.NombreVideo,
                    e.FechaInicio,
                    e.FechaFin,
                    e.Estado
                ORDER BY e.EjecucionID DESC
                """,
                limite,
            )

            columnas = [
                columna[0]
                for columna in cursor.description
            ]

            ejecuciones = [
                dict(zip(columnas, fila))
                for fila in cursor.fetchall()
            ]

            return {
                "total": len(ejecuciones),
                "ejecuciones": ejecuciones,
            }

        finally:
            conexion.close()

    except pyodbc.Error:
        raise HTTPException(
            status_code=503,
            detail="No fue posible consultar las ejecuciones.",
        )
