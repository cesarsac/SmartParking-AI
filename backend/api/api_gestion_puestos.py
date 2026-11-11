
from fastapi import APIRouter, HTTPException
from backend.base_datos.conexion_sqlserver import obtener_conexion_sqlserver

router = APIRouter(
    prefix="/api/puestos",
    tags=["Puestos"]
)


@router.get("/")
def consultar_puestos():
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


@router.get("/{puesto_id}")
def consultar_puesto(puesto_id: int):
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
