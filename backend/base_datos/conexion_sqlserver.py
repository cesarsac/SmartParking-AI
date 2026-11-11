
import os
from pathlib import Path

import pyodbc
from dotenv import load_dotenv


# Ruta raíz del proyecto SmartParking-AI
RUTA_PROYECTO = Path(__file__).resolve().parents[2]

# Cargar las variables de entorno
load_dotenv(RUTA_PROYECTO / ".env")


def obtener_conexion_sqlserver():
    """
    Establece una conexión con SmartParkingDB
    utilizando SQL Server en Docker.
    """

    servidor = os.getenv("SQL_SERVER", "127.0.0.1")
    puerto = os.getenv("SQL_PORT", "1433")
    base_datos = os.getenv("SQL_DATABASE", "SmartParkingDB")
    usuario = os.getenv("SQL_USER", "sa")

    # Misma contraseña utilizada por Docker Compose
    contrasena = os.getenv("MSSQL_SA_PASSWORD")

    if not contrasena:
        raise ValueError(
            "No se encontró MSSQL_SA_PASSWORD en .env"
        )

    cadena_conexion = (
        "DRIVER={ODBC Driver 18 for SQL Server};"
        f"SERVER={servidor},{puerto};"
        f"DATABASE={base_datos};"
        f"UID={usuario};"
        f"PWD={contrasena};"
        "Encrypt=yes;"
        "TrustServerCertificate=yes;"
        "Connection Timeout=5;"
    )

    return pyodbc.connect(cadena_conexion)

