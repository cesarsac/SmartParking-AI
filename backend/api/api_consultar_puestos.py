
# ============================================================
# SMARTPARKING AI - CONSULTA DE PUESTOS
# Archivo: api_consultar_puestos.py
# ============================================================
#
# RESPONSABILIDAD:
# Consultar los puestos registrados en SmartParkingDB.
#
# ENDPOINTS:
# GET /api/puestos/           Consultar todos los puestos.
# GET /api/puestos/{puesto_id} Consultar puesto por ID.
#
# No modifica información en SQL Server.
# ============================================================

from fastapi import APIRouter, HTTPException
import pyodbc

from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver
)

router = APIRouter(
    prefix="/api/puestos",
    tags=["Puestos"]
)


# ============================================================
# ENDPOINT 01: CONSULTAR TODOS LOS PUESTOS
# ============================================================

@router.get("/", summary="Consultar todos los puestos")
def consultar_puestos():
    """
    Obtiene todos los puestos registrados en SmartParkingDB.

    Incluye puestos activos e inactivos.
    Devuelve el total y una lista ordenada por PuestoID.

    Respuestas:
        200: Consulta exitosa.
        503: Error de conexión o consulta SQL Server.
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
                    CoordenadasJSON,
                    EstadoActual,
                    Activo,
                    FechaActualizacion
                FROM dbo.Puestos
                ORDER BY PuestoID
            """)

            columnas = [col[0] for col in cursor.description]

            puestos = [
                dict(zip(columnas, fila))
                for fila in cursor.fetchall()
            ]

            return {
                "total": len(puestos),
                "puestos": puestos
            }

        finally:
            conexion.close()

    except pyodbc.Error:
        raise HTTPException(
            status_code=503,
            detail="No fue posible consultar los puestos."
        )


# ============================================================
# ENDPOINT 02: CONSULTAR PUESTO POR ID
# ============================================================

@router.get(
    "/{puesto_id}",
    summary="Consultar un puesto por identificador"
)
def consultar_puesto_por_id(puesto_id: int):
    """
    Consulta un puesto específico mediante su PuestoID.

    Parámetros:
        puesto_id: identificador numérico del puesto.

    Respuestas:
        200: Puesto encontrado.
        404: Puesto inexistente.
        503: Error de SQL Server.
    """

    try:
        conexion = obtener_conexion_sqlserver()

        try:
            cursor = conexion.cursor()

            # Consulta parametrizada para evitar inyección SQL.
            cursor.execute("""
                SELECT
                    PuestoID,
                    ParqueaderoID,
                    CamaraID,
                    Codigo,
                    CoordenadasJSON,
                    EstadoActual,
                    Activo,
                    FechaActualizacion
                FROM dbo.Puestos
                WHERE PuestoID = ?
            """, (puesto_id,))

            fila = cursor.fetchone()

            if fila is None:
                raise HTTPException(
                    status_code=404,
                    detail="Puesto no encontrado"
                )

            columnas = [col[0] for col in cursor.description]

            return dict(zip(columnas, fila))

        finally:
            conexion.close()

    except pyodbc.Error:
        raise HTTPException(
            status_code=503,
            detail="No fue posible consultar el puesto."
        )
