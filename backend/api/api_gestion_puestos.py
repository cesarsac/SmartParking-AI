
# ============================================================
# SMARTPARKING AI - GESTIÓN DE PUESTOS
# Archivo: api_gestion_puestos.py
# ============================================================
#
# RESPONSABILIDAD:
# Administrar los puestos de estacionamiento.
#
# ENDPOINTS:
# POST /api/puestos/ - Registrar un nuevo puesto.
#
# ============================================================

import json
import pyodbc

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver
)


# ------------------------------------------------------------
# 1. CONFIGURACIÓN DEL ROUTER
# ------------------------------------------------------------

router = APIRouter(
    prefix="/api/puestos",
    tags=["Puestos"]
)


# ------------------------------------------------------------
# 2. MODELO DE DATOS DE ENTRADA
# ------------------------------------------------------------

# Define los datos que el cliente debe enviar al endpoint.
# FastAPI utiliza este modelo para validar la solicitud.

class PuestoCrear(BaseModel):

    ParqueaderoID: int = Field(gt=0)
    CamaraID: int = Field(gt=0)
    Codigo: str = Field(min_length=1, max_length=100)

    # Lista de cuatro puntos [x, y] que delimitan el puesto.
    Coordenadas: list[list[float]]


# ============================================================
# ENDPOINT 01: REGISTRAR UN NUEVO PUESTO
# ============================================================
#
# MÉTODO HTTP: POST
# RUTA: /api/puestos/
#
# OBJETIVO:
# Registrar un puesto asociado a un parqueadero y una cámara.
#
# VALIDACIONES:
# 1. El parqueadero debe existir y estar activo.
# 2. La cámara debe existir y estar activa.
# 3. La cámara debe pertenecer al parqueadero.
# 4. El código no debe estar duplicado en ese parqueadero.
# 5. Las coordenadas deben contener cuatro puntos válidos.
#
# RESPUESTAS:
# 201: Puesto creado.
# 400: Datos o relaciones inválidas.
# 404: Parqueadero o cámara inexistente.
# 409: Código de puesto duplicado.
# 503: Error de base de datos.
#
# ============================================================

@router.post(
    "/",
    status_code=201,
    summary="Registrar nuevo puesto",
    responses={
        400: {"description": "Datos inválidos o relaciones incorrectas."},
        404: {"description": "Parqueadero o cámara inexistente."},
        409: {"description": "Código de puesto duplicado."},
        422: {"description": "Error de validación de los datos enviados."},
        503: {"description": "Error de conexión con SQL Server."}
    }
)
def registrar_puesto(datos: PuestoCrear):

    # --------------------------------------------------------
    # PASO 1: VALIDAR LAS COORDENADAS
    # --------------------------------------------------------

    if (
        len(datos.Coordenadas) != 4
        or any(len(punto) != 2 for punto in datos.Coordenadas)
    ):
        raise HTTPException(
            status_code=400,
            detail="Se requieren exactamente cuatro puntos [x, y]."
        )

    # Convertir coordenadas a JSON para almacenarlas.
    coordenadas_json = json.dumps(datos.Coordenadas)

    # Normalizar el código eliminando espacios exteriores.
    codigo = datos.Codigo.strip()

    if not codigo:
        raise HTTPException(
            status_code=400,
            detail="El código del puesto no puede estar vacío."
        )

    conexion = None

    try:

        # ----------------------------------------------------
        # PASO 2: ESTABLECER CONEXIÓN SQL SERVER
        # ----------------------------------------------------

        conexion = obtener_conexion_sqlserver()
        cursor = conexion.cursor()

        # ----------------------------------------------------
        # PASO 3: VALIDAR PARQUEADERO
        # ----------------------------------------------------

        cursor.execute("""
            SELECT Activo
            FROM dbo.Parqueaderos
            WHERE ParqueaderoID = ?
        """, (datos.ParqueaderoID,))

        parqueadero = cursor.fetchone()

        if parqueadero is None:
            raise HTTPException(
                status_code=404,
                detail="El parqueadero no existe."
            )

        if not parqueadero[0]:
            raise HTTPException(
                status_code=400,
                detail="El parqueadero está inactivo."
            )

        # ----------------------------------------------------
        # PASO 4: VALIDAR CÁMARA Y SU RELACIÓN
        # ----------------------------------------------------

        cursor.execute("""
            SELECT ParqueaderoID, Activa
            FROM dbo.Camaras
            WHERE CamaraID = ?
        """, (datos.CamaraID,))

        camara = cursor.fetchone()

        if camara is None:
            raise HTTPException(
                status_code=404,
                detail="La cámara no existe."
            )

        if not camara[1]:
            raise HTTPException(
                status_code=400,
                detail="La cámara está inactiva."
            )

        if camara[0] != datos.ParqueaderoID:
            raise HTTPException(
                status_code=400,
                detail="La cámara no pertenece al parqueadero."
            )

        # ----------------------------------------------------
        # PASO 5: VALIDAR CÓDIGO DUPLICADO
        # ----------------------------------------------------

        cursor.execute("""
            SELECT PuestoID
            FROM dbo.Puestos
            WHERE ParqueaderoID = ?
              AND Codigo = ?
        """, (datos.ParqueaderoID, codigo))

        if cursor.fetchone() is not None:
            raise HTTPException(
                status_code=409,
                detail="Ya existe un puesto con ese código."
            )

        # ----------------------------------------------------
        # PASO 6: INSERTAR EL PUESTO
        # ----------------------------------------------------

        cursor.execute("""
            INSERT INTO dbo.Puestos (
                ParqueaderoID,
                CamaraID,
                Codigo,
                CoordenadasJSON,
                EstadoActual,
                Activo,
                FechaActualizacion
            )
            OUTPUT INSERTED.PuestoID
            VALUES (?, ?, ?, ?, 'DESCONOCIDO', 1, SYSDATETIME())
        """, (
            datos.ParqueaderoID,
            datos.CamaraID,
            codigo,
            coordenadas_json
        ))

        puesto_id = cursor.fetchone()[0]

        # Confirmar la transacción.
        conexion.commit()

        # ----------------------------------------------------
        # PASO 7: DEVOLVER RESPUESTA
        # ----------------------------------------------------

        return {
            "mensaje": "Puesto registrado correctamente.",
            "PuestoID": puesto_id,
            "ParqueaderoID": datos.ParqueaderoID,
            "CamaraID": datos.CamaraID,
            "Codigo": codigo,
            "EstadoActual": "DESCONOCIDO",
            "Activo": True
        }

    except HTTPException:
        # Conservar los códigos HTTP de las validaciones.
        raise

    except pyodbc.IntegrityError:
        # SQL Server protege la unicidad incluso si dos
        # solicitudes intentan insertar al mismo tiempo.
        if conexion is not None:
            conexion.rollback()

        raise HTTPException(
            status_code=409,
            detail="Conflicto de integridad al registrar el puesto."
        )

    except pyodbc.Error:
        if conexion is not None:
            conexion.rollback()

        raise HTTPException(
            status_code=503,
            detail="No fue posible registrar el puesto en SQL Server."
        )

    finally:
        # Cerrar la conexión independientemente del resultado.
        if conexion is not None:
            conexion.close()


# ============================================================
# MODELO DE DATOS: ACTUALIZACIÓN DE PUESTOS
# ============================================================
#
# Define los campos que pueden modificarse.
#
# ParqueaderoID no se incluye porque debe permanecer fijo.
# PuestoID se recibe mediante la URL.
#
# ============================================================

class PuestoActualizar(BaseModel):

    CamaraID: int = Field(gt=0)

    Codigo: str = Field(
        min_length=1,
        max_length=100
    )

    Coordenadas: list[list[float]]


# ============================================================
# ENDPOINT 02: ACTUALIZAR UN PUESTO
# ============================================================
#
# MÉTODO HTTP: PUT
# RUTA: /api/puestos/{puesto_id}
#
# OBJETIVO:
# Actualizar la información de un puesto existente,
# conservando su parqueadero original.
#
# VALIDACIONES:
# 1. El puesto debe existir y estar activo.
# 2. La cámara debe existir y estar activa.
# 3. La cámara debe pertenecer al parqueadero del puesto.
# 4. El código no puede duplicarse en el parqueadero.
# 5. Las coordenadas deben contener cuatro puntos [x, y].
#
# RESPUESTAS:
# 200: Puesto actualizado correctamente.
# 400: Datos inválidos o puesto/cámara inactivos.
# 404: Puesto o cámara inexistente.
# 409: Código duplicado.
# 503: Error de SQL Server.
#
# ============================================================

@router.put(
    "/{puesto_id}",
    summary="Actualizar información de un puesto",
    responses={
        400: {"description": "Datos inválidos, puesto o cámara inactivos, o cámara de otro parqueadero."},
        404: {"description": "El puesto o la cámara no existe."},
        409: {"description": "Código duplicado o conflicto al actualizar el puesto."},
        422: {"description": "Error de validación de los datos enviados."},
        503: {"description": "Error de conexión o consulta a SQL Server."}
    }
)
def actualizar_puesto(puesto_id: int, datos: PuestoActualizar):

    # --------------------------------------------------------
    # PASO 1: VALIDAR LOS DATOS DE ENTRADA
    # --------------------------------------------------------

    if (
        len(datos.Coordenadas) != 4
        or any(len(punto) != 2 for punto in datos.Coordenadas)
    ):
        raise HTTPException(
            status_code=400,
            detail="Se requieren exactamente cuatro puntos [x, y]."
        )

    codigo = datos.Codigo.strip()

    if not codigo:
        raise HTTPException(
            status_code=400,
            detail="El código del puesto no puede estar vacío."
        )

    coordenadas_json = json.dumps(datos.Coordenadas)

    conexion = None

    try:

        # ----------------------------------------------------
        # PASO 2: CONECTAR CON SQL SERVER
        # ----------------------------------------------------

        conexion = obtener_conexion_sqlserver()
        cursor = conexion.cursor()

        # ----------------------------------------------------
        # PASO 3: CONSULTAR EL PUESTO EXISTENTE
        # ----------------------------------------------------

        # Se recupera ParqueaderoID desde SQL Server.
        # El cliente no puede modificar esta relación.

        cursor.execute("""
            SELECT ParqueaderoID, Activo
            FROM dbo.Puestos
            WHERE PuestoID = ?
        """, (puesto_id,))

        puesto = cursor.fetchone()

        if puesto is None:
            raise HTTPException(
                status_code=404,
                detail="El puesto no existe."
            )

        parqueadero_id = puesto[0]

        if not puesto[1]:
            raise HTTPException(
                status_code=400,
                detail="No se puede actualizar un puesto inactivo."
            )

        # ----------------------------------------------------
        # PASO 4: VALIDAR LA CÁMARA
        # ----------------------------------------------------

        cursor.execute("""
            SELECT ParqueaderoID, Activa
            FROM dbo.Camaras
            WHERE CamaraID = ?
        """, (datos.CamaraID,))

        camara = cursor.fetchone()

        if camara is None:
            raise HTTPException(
                status_code=404,
                detail="La cámara no existe."
            )

        if not camara[1]:
            raise HTTPException(
                status_code=400,
                detail="La cámara está inactiva."
            )

        if camara[0] != parqueadero_id:
            raise HTTPException(
                status_code=400,
                detail="La cámara no pertenece al parqueadero del puesto."
            )

        # ----------------------------------------------------
        # PASO 5: VERIFICAR CÓDIGOS DUPLICADOS
        # ----------------------------------------------------

        # Se excluye el propio puesto para permitir
        # conservar su código actual.

        cursor.execute("""
            SELECT PuestoID
            FROM dbo.Puestos
            WHERE ParqueaderoID = ?
              AND Codigo = ?
              AND PuestoID <> ?
        """, (parqueadero_id, codigo, puesto_id))

        if cursor.fetchone() is not None:
            raise HTTPException(
                status_code=409,
                detail="Ya existe otro puesto con ese código."
            )

        # ----------------------------------------------------
        # PASO 6: ACTUALIZAR EL REGISTRO
        # ----------------------------------------------------

        cursor.execute("""
            UPDATE dbo.Puestos
            SET
                CamaraID = ?,
                Codigo = ?,
                CoordenadasJSON = ?,
                FechaActualizacion = SYSDATETIME()
            WHERE PuestoID = ?
              AND Activo = 1
        """, (
            datos.CamaraID,
            codigo,
            coordenadas_json,
            puesto_id
        ))

        # Confirmar que el UPDATE afectó al puesto.
        if cursor.rowcount == 0:
            conexion.rollback()

            raise HTTPException(
                status_code=409,
                detail="El puesto ya no está activo o no pudo actualizarse."
            )

        conexion.commit()

        # ----------------------------------------------------
        # PASO 7: DEVOLVER RESULTADO
        # ----------------------------------------------------

        return {
            "mensaje": "Puesto actualizado correctamente.",
            "PuestoID": puesto_id,
            "ParqueaderoID": parqueadero_id,
            "CamaraID": datos.CamaraID,
            "Codigo": codigo,
            "Coordenadas": datos.Coordenadas
        }

    except HTTPException:
        if conexion is not None:
            conexion.rollback()
        raise

    except pyodbc.IntegrityError:
        if conexion is not None:
            conexion.rollback()

        raise HTTPException(
            status_code=409,
            detail="Conflicto de integridad al actualizar el puesto."
        )

    except pyodbc.Error:
        if conexion is not None:
            conexion.rollback()

        raise HTTPException(
            status_code=503,
            detail="No fue posible actualizar el puesto en SQL Server."
        )

    finally:
        if conexion is not None:
            conexion.close()


# ============================================================
# ENDPOINT 03: DESACTIVAR UN PUESTO
# ============================================================
#
# MÉTODO HTTP: DELETE
# RUTA: /api/puestos/{puesto_id}
#
# OBJETIVO:
# Desactivar un puesto sin eliminarlo físicamente
# de la base de datos SmartParkingDB.
#
# FUNCIONAMIENTO:
# 1. Recibe el identificador del puesto.
# 2. Verifica que el puesto exista.
# 3. Comprueba que se encuentre activo.
# 4. Actualiza el campo Activo a 0.
# 5. Actualiza FechaActualizacion.
# 6. Confirma los cambios en SQL Server.
#
# REGLAS DE NEGOCIO:
# - No se elimina físicamente el registro.
# - Se conserva el ParqueaderoID original.
# - Se conservan las coordenadas y el código.
# - Se conserva el EstadoActual.
# - No se permite desactivar dos veces el mismo puesto.
#
# RESPUESTAS HTTP:
# 200: Puesto desactivado correctamente.
# 404: El puesto no existe.
# 409: El puesto ya se encuentra inactivo.
# 503: Error de SQL Server.
#
# ============================================================

@router.delete(
    "/{puesto_id}",
    summary="Desactivar puesto",
    responses={
        404: {"description": "El puesto no existe."},
        409: {"description": "El puesto ya se encuentra inactivo."},
        422: {"description": "El identificador del puesto no es válido."},
        503: {"description": "Error de conexión o actualización en SQL Server."}
    }
)
def desactivar_puesto(puesto_id: int):

    conexion = None

    try:

        # ----------------------------------------------------
        # PASO 1: ESTABLECER CONEXIÓN CON SQL SERVER
        # ----------------------------------------------------

        conexion = obtener_conexion_sqlserver()
        cursor = conexion.cursor()

        # ----------------------------------------------------
        # PASO 2: VERIFICAR QUE EL PUESTO EXISTA
        # ----------------------------------------------------

        cursor.execute("""
            SELECT
                PuestoID,
                ParqueaderoID,
                Codigo,
                Activo
            FROM dbo.Puestos
            WHERE PuestoID = ?
        """, (puesto_id,))

        puesto = cursor.fetchone()

        if puesto is None:
            raise HTTPException(
                status_code=404,
                detail="El puesto no existe."
            )

        # ----------------------------------------------------
        # PASO 3: VERIFICAR SI ESTÁ ACTIVO
        # ----------------------------------------------------

        if not puesto[3]:
            raise HTTPException(
                status_code=409,
                detail="El puesto ya se encuentra inactivo."
            )

        # ----------------------------------------------------
        # PASO 4: REALIZAR DESACTIVACIÓN LÓGICA
        # ----------------------------------------------------

        # No se utiliza DELETE FROM.
        # Se modifica únicamente el estado de activación
        # y la fecha de actualización.

        cursor.execute("""
            UPDATE dbo.Puestos
            SET
                Activo = 0,
                FechaActualizacion = SYSDATETIME()
            WHERE PuestoID = ?
              AND Activo = 1
        """, (puesto_id,))

        # Verificar que realmente se actualizó una fila.
        if cursor.rowcount != 1:
            conexion.rollback()

            raise HTTPException(
                status_code=409,
                detail="El puesto ya no está activo."
            )

        # ----------------------------------------------------
        # PASO 5: CONFIRMAR LA TRANSACCIÓN
        # ----------------------------------------------------

        conexion.commit()

        # ----------------------------------------------------
        # PASO 6: DEVOLVER RESPUESTA JSON
        # ----------------------------------------------------

        return {
            "mensaje": "Puesto desactivado correctamente.",
            "PuestoID": puesto_id,
            "ParqueaderoID": puesto[1],
            "Codigo": puesto[2],
            "Activo": False
        }

    except HTTPException:
        if conexion is not None:
            conexion.rollback()
        raise

    except pyodbc.Error:
        if conexion is not None:
            conexion.rollback()

        raise HTTPException(
            status_code=503,
            detail="No fue posible desactivar el puesto."
        )

    finally:
        # Liberar la conexión a SQL Server.
        if conexion is not None:
            conexion.close()
