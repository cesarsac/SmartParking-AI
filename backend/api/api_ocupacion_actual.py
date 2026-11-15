
# ============================================================
# SMARTPARKING AI - CONSULTA DE OCUPACIÓN ACTUAL
# Archivo: api_ocupacion_actual.py
# ============================================================

from fastapi import APIRouter, HTTPException
import pyodbc

from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver
)

router = APIRouter(
    prefix="/api/ocupacion",
    tags=["Ocupación"]
)


# ============================================================
# ENDPOINT: CONSULTAR OCUPACIÓN ACTUAL
# GET /api/ocupacion/actual
# ============================================================

@router.get(
    "/actual",
    summary="Consultar ocupación actual del parqueadero"
)
def consultar_ocupacion_actual():
    """
    Consulta los puestos activos y sus estados actuales.

    Devuelve:
        - Total de puestos.
        - Puestos libres.
        - Puestos ocupados.
        - Puestos desconocidos.
        - Porcentaje de ocupación.
        - Detalle de los puestos.
    """

    try:
        conexion = obtener_conexion_sqlserver()

        try:
            cursor = conexion.cursor()

            cursor.execute("""
                SELECT
                    PuestoID,
                    ParqueaderoID,
                    CamaraID,
                    Codigo,
                    EstadoActual,
                    FechaActualizacion
                FROM dbo.Puestos
                WHERE Activo = 1
                ORDER BY Codigo
            """)

            columnas = [
                columna[0]
                for columna in cursor.description
            ]

            puestos = [
                dict(zip(columnas, fila))
                for fila in cursor.fetchall()
            ]

            total = len(puestos)

            libres = sum(
                p["EstadoActual"] == "LIBRE"
                for p in puestos
            )

            ocupados = sum(
                p["EstadoActual"] == "OCUPADO"
                for p in puestos
            )

            desconocidos = total - libres - ocupados

            porcentaje_ocupacion = (
                round((ocupados / total) * 100, 2)
                if total > 0
                else 0
            )

            return {
                "total_puestos": total,
                "libres": libres,
                "ocupados": ocupados,
                "desconocidos": desconocidos,
                "porcentaje_ocupacion": porcentaje_ocupacion,
                "puestos": puestos
            }

        finally:
            conexion.close()

    except pyodbc.Error as error:
        raise HTTPException(
            status_code=503,
            detail="No fue posible consultar la ocupación."
        ) from error
