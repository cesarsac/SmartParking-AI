
"""
SMARTPARKING AI
Módulo: Consulta de detecciones CNN.

Responsabilidades:
1. Consultar el historial de detecciones.
2. Filtrar detecciones por ejecución.
3. Consultar estados y confianza del modelo.

Este módulo no modifica información en SQL Server.
"""

from fastapi import APIRouter, HTTPException, Query
import pyodbc

from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver,
)


router = APIRouter(
    prefix="/api/detecciones",
    tags=["Detecciones CNN"],
)


# ============================================================
# ENDPOINT 01: CONSULTAR DETECCIONES
# GET /api/detecciones/
# ============================================================

@router.get("/", summary="Consultar detecciones CNN")
def consultar_detecciones(
    ejecucion_id: int | None = Query(default=None, ge=1),
    limite: int = Query(default=100, ge=1, le=1000),
):
    """
    Consulta detecciones almacenadas en SQL Server.

    Parámetros:
        ejecucion_id: filtra por ejecución (opcional).
        limite: cantidad máxima de registros.

    Retorna:
        Total de registros obtenidos y lista de detecciones.
    """

    try:
        conexion = obtener_conexion_sqlserver()

        try:
            cursor = conexion.cursor()

            consulta = """
                SELECT TOP (?)
                    d.DeteccionID,
                    d.EjecucionID,
                    p.Codigo AS Puesto,
                    d.CamaraID,
                    d.ModeloID,
                    d.EstadoDetectado,
                    d.Confianza,
                    d.Fotograma,
                    d.FechaDeteccion
                FROM dbo.Detecciones AS d
                INNER JOIN dbo.Puestos AS p
                    ON d.PuestoID = p.PuestoID
            """

            parametros = [limite]

            if ejecucion_id is not None:
                consulta += " WHERE d.EjecucionID = ?"
                parametros.append(ejecucion_id)

            consulta += " ORDER BY d.DeteccionID DESC"

            cursor.execute(consulta, *parametros)

            columnas = [
                columna[0]
                for columna in cursor.description
            ]

            detecciones = [
                dict(zip(columnas, fila))
                for fila in cursor.fetchall()
            ]

            return {
                "total": len(detecciones),
                "ejecucion_id": ejecucion_id,
                "detecciones": detecciones,
            }

        finally:
            conexion.close()

    except pyodbc.Error:
        raise HTTPException(
            status_code=503,
            detail="No fue posible consultar las detecciones.",
        )
