
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import Optional
from backend.base_datos.conexion_sqlserver import obtener_conexion_sqlserver

router = APIRouter(
    prefix="/api/camaras",
    tags=["Camaras"]
)


class CamaraDatos(BaseModel):
    ParqueaderoID: int = Field(gt=0)
    Nombre: str = Field(min_length=1, max_length=100)
    FuenteVideo: Optional[str] = Field(default=None, max_length=500)
    TipoFuente: str = Field(default="MP4", min_length=1, max_length=20)


def convertir_camara(fila):
    return {
        "CamaraID": fila.CamaraID,
        "ParqueaderoID": fila.ParqueaderoID,
        "Nombre": fila.Nombre,
        "FuenteVideo": fila.FuenteVideo,
        "TipoFuente": fila.TipoFuente,
        "Activa": bool(fila.Activa),
        "FechaCreacion": fila.FechaCreacion.isoformat()
    }


@router.get("/")
def consultar_camaras():
    with obtener_conexion_sqlserver() as conexion:
        cursor = conexion.cursor()
        cursor.execute("""
            SELECT CamaraID, ParqueaderoID, Nombre,
                   FuenteVideo, TipoFuente, Activa, FechaCreacion
            FROM dbo.Camaras
            ORDER BY CamaraID
        """)
        camaras = [convertir_camara(f) for f in cursor.fetchall()]

    return {"total": len(camaras), "camaras": camaras}


@router.get("/parqueadero/{parqueadero_id}")
def consultar_camaras_parqueadero(parqueadero_id: int):
    with obtener_conexion_sqlserver() as conexion:
        cursor = conexion.cursor()
        cursor.execute("""
            SELECT CamaraID, ParqueaderoID, Nombre,
                   FuenteVideo, TipoFuente, Activa, FechaCreacion
            FROM dbo.Camaras
            WHERE ParqueaderoID = ?
            ORDER BY CamaraID
        """, parqueadero_id)
        camaras = [convertir_camara(f) for f in cursor.fetchall()]

    return {"total": len(camaras), "camaras": camaras}


@router.get("/{camara_id}")
def consultar_camara(camara_id: int):
    with obtener_conexion_sqlserver() as conexion:
        cursor = conexion.cursor()
        cursor.execute("""
            SELECT CamaraID, ParqueaderoID, Nombre,
                   FuenteVideo, TipoFuente, Activa, FechaCreacion
            FROM dbo.Camaras
            WHERE CamaraID = ?
        """, camara_id)
        fila = cursor.fetchone()

    if fila is None:
        raise HTTPException(404, "Camara no encontrada")

    return convertir_camara(fila)


@router.post("/", status_code=status.HTTP_201_CREATED)
def registrar_camara(datos: CamaraDatos):
    with obtener_conexion_sqlserver() as conexion:
        cursor = conexion.cursor()

        cursor.execute("""
            SELECT 1 FROM dbo.Parqueaderos
            WHERE ParqueaderoID = ? AND Activo = 1
        """, datos.ParqueaderoID)

        if cursor.fetchone() is None:
            raise HTTPException(
                404, "Parqueadero no encontrado o inactivo"
            )

        cursor.execute("""
            SELECT 1 FROM dbo.Camaras
            WHERE ParqueaderoID = ? AND Nombre = ?
        """, datos.ParqueaderoID, datos.Nombre)

        if cursor.fetchone():
            raise HTTPException(
                409, "Ya existe una camara con este nombre"
            )

        cursor.execute("""
            INSERT INTO dbo.Camaras
                (ParqueaderoID, Nombre, FuenteVideo, TipoFuente)
            OUTPUT INSERTED.CamaraID
            VALUES (?, ?, ?, ?)
        """, datos.ParqueaderoID, datos.Nombre,
             datos.FuenteVideo, datos.TipoFuente)

        camara_id = cursor.fetchone()[0]
        conexion.commit()

    return {
        "mensaje": "Camara registrada correctamente",
        "CamaraID": camara_id
    }


@router.put("/{camara_id}")
def actualizar_camara(camara_id: int, datos: CamaraDatos):
    with obtener_conexion_sqlserver() as conexion:
        cursor = conexion.cursor()

        cursor.execute("""
            SELECT 1 FROM dbo.Camaras WHERE CamaraID = ?
        """, camara_id)
        if cursor.fetchone() is None:
            raise HTTPException(404, "Camara no encontrada")

        cursor.execute("""
            SELECT 1 FROM dbo.Parqueaderos
            WHERE ParqueaderoID = ? AND Activo = 1
        """, datos.ParqueaderoID)
        if cursor.fetchone() is None:
            raise HTTPException(
                404, "Parqueadero no encontrado o inactivo"
            )

        cursor.execute("""
            SELECT 1 FROM dbo.Camaras
            WHERE ParqueaderoID = ?
              AND Nombre = ?
              AND CamaraID <> ?
        """, datos.ParqueaderoID, datos.Nombre, camara_id)
        if cursor.fetchone():
            raise HTTPException(
                409, "Ya existe otra camara con este nombre"
            )

        cursor.execute("""
            UPDATE dbo.Camaras
            SET ParqueaderoID = ?, Nombre = ?,
                FuenteVideo = ?, TipoFuente = ?
            WHERE CamaraID = ?
        """, datos.ParqueaderoID, datos.Nombre,
             datos.FuenteVideo, datos.TipoFuente, camara_id)

        conexion.commit()

    return {
        "mensaje": "Camara actualizada correctamente",
        "CamaraID": camara_id
    }


@router.delete("/{camara_id}")
def desactivar_camara(camara_id: int):
    with obtener_conexion_sqlserver() as conexion:
        cursor = conexion.cursor()

        cursor.execute("""
            UPDATE dbo.Camaras
            SET Activa = 0
            WHERE CamaraID = ?
        """, camara_id)

        if cursor.rowcount == 0:
            raise HTTPException(404, "Camara no encontrada")

        conexion.commit()

    return {
        "mensaje": "Camara desactivada correctamente",
        "CamaraID": camara_id
    }
