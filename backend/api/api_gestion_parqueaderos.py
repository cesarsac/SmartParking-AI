
from fastapi import APIRouter, HTTPException
from backend.base_datos.conexion_sqlserver import obtener_conexion_sqlserver
from pydantic import BaseModel, Field
from typing import Optional


router = APIRouter(
    prefix="/api/parqueaderos",
    tags=["Parqueaderos"]
)


@router.get("/", summary="Consultar parqueaderos")
def consultar_parqueaderos():
    conexion = None

    try:
        conexion = obtener_conexion_sqlserver()
        cursor = conexion.cursor()

        cursor.execute("""
            SELECT
                ParqueaderoID,
                Nombre,
                Ubicacion,
                Descripcion,
                Activo,
                FechaCreacion
            FROM dbo.Parqueaderos
            ORDER BY ParqueaderoID
        """)

        columnas = [columna[0] for columna in cursor.description]

        parqueaderos = [
            dict(zip(columnas, fila))
            for fila in cursor.fetchall()
        ]

        return {
            "total": len(parqueaderos),
            "parqueaderos": parqueaderos
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Error al consultar los parqueaderos"
        )

    finally:
        if conexion is not None:
            conexion.close()


@router.get("/{parqueadero_id}", summary="Consultar parqueadero por ID")
def consultar_parqueadero_por_id(parqueadero_id: int):
    conexion = None

    try:
        conexion = obtener_conexion_sqlserver()
        cursor = conexion.cursor()

        cursor.execute("""
            SELECT
                ParqueaderoID,
                Nombre,
                Ubicacion,
                Descripcion,
                Activo,
                FechaCreacion
            FROM dbo.Parqueaderos
            WHERE ParqueaderoID = ?
        """, (parqueadero_id,))

        fila = cursor.fetchone()

        if fila is None:
            raise HTTPException(
                status_code=404,
                detail="Parqueadero no encontrado"
            )

        columnas = [columna[0] for columna in cursor.description]

        return dict(zip(columnas, fila))

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Error al consultar el parqueadero"
        )

    finally:
        if conexion is not None:
            conexion.close()


# Datos necesarios para registrar un parqueadero
class ParqueaderoCrear(BaseModel):
    Nombre: str = Field(min_length=1, max_length=200)
    Ubicacion: Optional[str] = None
    Descripcion: Optional[str] = None


@router.post(
    "/",
    status_code=201,
    summary="Registrar nuevo parqueadero"
)
def registrar_parqueadero(datos: ParqueaderoCrear):
    conexion = None

    try:
        conexion = obtener_conexion_sqlserver()
        cursor = conexion.cursor()

        # Verificar que el nombre no esté registrado
        cursor.execute(
            """
            SELECT ParqueaderoID
            FROM dbo.Parqueaderos
            WHERE Nombre = ?
            """,
            (datos.Nombre,)
        )

        if cursor.fetchone():
            raise HTTPException(
                status_code=409,
                detail="Ya existe un parqueadero con este nombre"
            )

        # Registrar parqueadero y recuperar su ID
        cursor.execute(
            """
            INSERT INTO dbo.Parqueaderos
                (Nombre, Ubicacion, Descripcion)
            OUTPUT INSERTED.ParqueaderoID
            VALUES (?, ?, ?)
            """,
            (
                datos.Nombre,
                datos.Ubicacion,
                datos.Descripcion
            )
        )

        parqueadero_id = cursor.fetchone()[0]
        cursor.close()
        conexion.commit()

        return {
            "mensaje": "Parqueadero registrado correctamente",
            "ParqueaderoID": parqueadero_id,
            "Nombre": datos.Nombre
        }

    except HTTPException:
        raise

    except Exception:
        if conexion is not None:
            conexion.rollback()

        raise HTTPException(
            status_code=500,
            detail="Error al registrar el parqueadero"
        )

    finally:
        if conexion is not None:
            conexion.close()

class ParqueaderoActualizar(BaseModel):
    Nombre: str = Field(min_length=1, max_length=200)
    Ubicacion: Optional[str] = None
    Descripcion: Optional[str] = None


@router.put(
    "/{parqueadero_id}",
    summary="Actualizar información de parqueadero"
)
def actualizar_parqueadero(
    parqueadero_id: int,
    datos: ParqueaderoActualizar
):
    conexion = None

    try:
        conexion = obtener_conexion_sqlserver()
        cursor = conexion.cursor()

        cursor.execute(
            """
            SELECT ParqueaderoID
            FROM dbo.Parqueaderos
            WHERE ParqueaderoID = ?
            """,
            (parqueadero_id,)
        )

        if cursor.fetchone() is None:
            raise HTTPException(
                status_code=404,
                detail="Parqueadero no encontrado"
            )

        cursor.execute(
            """
            SELECT ParqueaderoID
            FROM dbo.Parqueaderos
            WHERE Nombre = ?
              AND ParqueaderoID <> ?
            """,
            (datos.Nombre, parqueadero_id)
        )

        if cursor.fetchone():
            raise HTTPException(
                status_code=409,
                detail="Ya existe otro parqueadero con este nombre"
            )

        cursor.execute(
            """
            UPDATE dbo.Parqueaderos
            SET Nombre = ?,
                Ubicacion = ?,
                Descripcion = ?
            WHERE ParqueaderoID = ?
            """,
            (
                datos.Nombre,
                datos.Ubicacion,
                datos.Descripcion,
                parqueadero_id
            )
        )

        conexion.commit()

        return {
            "mensaje": "Parqueadero actualizado correctamente",
            "ParqueaderoID": parqueadero_id
        }

    except HTTPException:
        raise

    except Exception:
        if conexion is not None:
            conexion.rollback()

        raise HTTPException(
            status_code=500,
            detail="Error al actualizar el parqueadero"
        )

    finally:
        if conexion is not None:
            conexion.close()


@router.delete(
    "/{parqueadero_id}",
    summary="Desactivar parqueadero"
)
def desactivar_parqueadero(parqueadero_id: int):
    conexion = None

    try:
        conexion = obtener_conexion_sqlserver()
        cursor = conexion.cursor()

        cursor.execute(
            """
            UPDATE dbo.Parqueaderos
            SET Activo = 0
            WHERE ParqueaderoID = ?
              AND Activo = 1
            """,
            (parqueadero_id,)
        )

        if cursor.rowcount == 0:
            cursor.execute(
                """
                SELECT ParqueaderoID
                FROM dbo.Parqueaderos
                WHERE ParqueaderoID = ?
                """,
                (parqueadero_id,)
            )

            if cursor.fetchone() is None:
                raise HTTPException(
                    status_code=404,
                    detail="Parqueadero no encontrado"
                )

            return {
                "mensaje": "El parqueadero ya estaba desactivado",
                "ParqueaderoID": parqueadero_id
            }

        conexion.commit()

        return {
            "mensaje": "Parqueadero desactivado correctamente",
            "ParqueaderoID": parqueadero_id
        }

    except HTTPException:
        raise

    except Exception:
        if conexion is not None:
            conexion.rollback()

        raise HTTPException(
            status_code=500,
            detail="Error al desactivar el parqueadero"
        )

    finally:
        if conexion is not None:
            conexion.close()