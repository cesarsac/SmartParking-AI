
from fastapi import APIRouter, HTTPException
import pyodbc

from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver
)

router = APIRouter(
    prefix="/api/puestos",
    tags=["Puestos"]
)


@router.get("/")
def consultar_puestos():
    """Consulta los puestos registrados en SmartParkingDB."""

    try:
        with obtener_conexion_sqlserver() as conexion:
            cursor = conexion.cursor()

            cursor.execute("""
                SELECT
                    PuestoID,
                    ParqueaderoID,
                    CamaraID,
                    Codigo,
                    CoordenadasJSON,
                    EstadoActual,
                    Activo
                FROM dbo.Puestos
                ORDER BY Codigo
            """)

            columnas = [
                columna[0] for columna in cursor.description
            ]

            puestos = [
                dict(zip(columnas, fila))
                for fila in cursor.fetchall()
            ]

            cursor.close()

        return {
            "total": len(puestos),
            "puestos": puestos
        }

    except pyodbc.Error:
        raise HTTPException(
            status_code=503,
            detail="No fue posible consultar los puestos en SQL Server."
        )
