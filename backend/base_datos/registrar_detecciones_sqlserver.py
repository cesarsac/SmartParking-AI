
"""
SMARTPARKING AI
Módulo: Persistencia de detecciones CNN en SQL Server.

Responsabilidades:
1. Crear y finalizar ejecuciones del análisis CNN.
2. Registrar detecciones asociadas a una ejecución.
3. Evitar detecciones repetidas sin cambios de estado.
4. Actualizar el estado actual de cada puesto.
5. Garantizar transacciones SQL Server.
"""

from pathlib import Path

from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver,
)


MODELO_ID = 1


# ============================================================
# FUNCIÓN 1: INICIAR EJECUCIÓN
# ============================================================

def iniciar_ejecucion(nombre_video):
    """
    Crea una ejecución del análisis CNN.

    Retorna:
        EjecucionID generado por SQL Server.
    """

    nombre_video = Path(str(nombre_video)).name

    if not nombre_video:
        raise ValueError("El nombre del video es obligatorio.")

    conexion = obtener_conexion_sqlserver()

    try:
        conexion.autocommit = False
        cursor = conexion.cursor()

        cursor.execute(
            """
            INSERT INTO dbo.EjecucionesAnalisis
            (
                NombreVideo,
                FechaInicio,
                Estado
            )
            OUTPUT INSERTED.EjecucionID
            VALUES
            (
                ?,
                SYSDATETIME(),
                'EN_PROCESO'
            )
            """,
            nombre_video
        )

        ejecucion_id = int(cursor.fetchone()[0])

        # Liberar resultados antes de confirmar.
        cursor.close()

        conexion.commit()

        return ejecucion_id

    except Exception:
        conexion.rollback()
        raise

    finally:
        conexion.close()


# ============================================================
# FUNCIÓN 2: FINALIZAR EJECUCIÓN
# ============================================================

def finalizar_ejecucion(ejecucion_id, estado="FINALIZADO"):
    """
    Finaliza una ejecución y registra su fecha de cierre.

    El estado debe existir entre los valores permitidos
    por CK_EjecucionesAnalisis_Estado.
    """

    estados_validos = ("FINALIZADO", "FALLIDO")

    if estado not in estados_validos:
        raise ValueError(
            f"Estado de finalización inválido: {estado}"
        )

    conexion = obtener_conexion_sqlserver()

    try:
        conexion.autocommit = False
        cursor = conexion.cursor()

        cursor.execute(
            """
            UPDATE dbo.EjecucionesAnalisis
            SET
                FechaFin = SYSDATETIME(),
                Estado = ?
            WHERE EjecucionID = ?
              AND Estado = 'EN_PROCESO'
            """,
            estado,
            ejecucion_id
        )

        if cursor.rowcount != 1:
            raise ValueError(
                f"No existe una ejecución en proceso "
                f"con ID {ejecucion_id}."
            )

        conexion.commit()

    except Exception:
        conexion.rollback()
        raise

    finally:
        conexion.close()


# ============================================================
# FUNCIÓN 3: REGISTRAR DETECCIONES
# ============================================================

def registrar_detecciones(
    resultados,
    numero_fotograma,
    modelo_id=MODELO_ID,
    ejecucion_id=None
):
    """
    Registra las detecciones confirmadas.

    Parámetros:
        resultados: lista de diccionarios:
            Puesto: código del puesto.
            Estado: LIBRE u OCUPADO.
            Confianza: valor entre 0 y 1, o porcentaje.
        numero_fotograma: fotograma analizado.
        modelo_id: identificador del modelo CNN.
        ejecucion_id: ejecución a la que pertenecen.

    Comportamiento:
        - Si ejecucion_id existe, registra el estado inicial
          de cada puesto y después solo sus cambios.
        - Si ejecucion_id es None, conserva el
          comportamiento original para pruebas anteriores.

    Retorna:
        Número de detecciones insertadas.
    """

    if not resultados:
        return 0

    if numero_fotograma < 0:
        raise ValueError(
            "El número de fotograma no puede ser negativo."
        )

    codigos = [r["Puesto"] for r in resultados]

    if len(codigos) != len(set(codigos)):
        raise ValueError(
            "Existen códigos de puesto duplicados."
        )

    conexion = obtener_conexion_sqlserver()

    try:
        conexion.autocommit = False
        cursor = conexion.cursor()

        # ----------------------------------------------------
        # Validar modelo CNN
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT ModeloID
            FROM dbo.ModelosIA
            WHERE ModeloID = ?
              AND Activo = 1
            """,
            modelo_id
        )

        if cursor.fetchone() is None:
            raise ValueError(
                f"El modelo {modelo_id} no existe o no está activo."
            )

        # ----------------------------------------------------
        # Validar ejecución
        # ----------------------------------------------------

        if ejecucion_id is not None:
            cursor.execute(
                """
                SELECT Estado
                FROM dbo.EjecucionesAnalisis
                WHERE EjecucionID = ?
                """,
                ejecucion_id
            )

            fila_ejecucion = cursor.fetchone()

            if fila_ejecucion is None:
                raise ValueError(
                    f"No existe la ejecución {ejecucion_id}."
                )

            if fila_ejecucion[0] != "EN_PROCESO":
                raise ValueError(
                    f"La ejecución {ejecucion_id} "
                    "no está en proceso."
                )

        cantidad = 0

        # ----------------------------------------------------
        # Procesar cada puesto
        # ----------------------------------------------------

        for resultado in resultados:

            codigo = resultado["Puesto"]
            estado = str(resultado["Estado"]).upper().strip()

            if estado not in ("LIBRE", "OCUPADO"):
                raise ValueError(
                    f"Estado inválido para {codigo}: {estado}"
                )

            confianza = resultado.get("Confianza")

            if confianza is not None:
                confianza = float(confianza)

                if 1 < confianza <= 100:
                    confianza /= 100.0

                if not 0 <= confianza <= 1:
                    raise ValueError(
                        f"Confianza inválida para {codigo}."
                    )

            cursor.execute(
                """
                SELECT PuestoID, CamaraID
                FROM dbo.Puestos
                WHERE Codigo = ?
                  AND Activo = 1
                """,
                codigo
            )

            fila = cursor.fetchone()

            if fila is None:
                raise ValueError(
                    f"No existe un puesto activo: {codigo}"
                )

            puesto_id, camara_id = fila

            # ------------------------------------------------
            # Consultar el último estado de esta ejecución
            # ------------------------------------------------

            if ejecucion_id is not None:

                cursor.execute(
                    """
                    SELECT TOP (1)
                        EstadoDetectado
                    FROM dbo.Detecciones
                    WHERE PuestoID = ?
                      AND EjecucionID = ?
                    ORDER BY DeteccionID DESC
                    """,
                    puesto_id,
                    ejecucion_id
                )

                ultima_deteccion = cursor.fetchone()

                if (
                    ultima_deteccion is not None
                    and ultima_deteccion[0] == estado
                ):
                    # No hubo cambio de estado.
                    continue

            # ------------------------------------------------
            # Insertar detección
            # ------------------------------------------------

            cursor.execute(
                """
                INSERT INTO dbo.Detecciones
                (
                    PuestoID,
                    CamaraID,
                    ModeloID,
                    EjecucionID,
                    EstadoDetectado,
                    Confianza,
                    Fotograma
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                puesto_id,
                camara_id,
                modelo_id,
                ejecucion_id,
                estado,
                confianza,
                numero_fotograma
            )

            # ------------------------------------------------
            # Actualizar estado actual del puesto
            # ------------------------------------------------

            cursor.execute(
                """
                UPDATE dbo.Puestos
                SET
                    EstadoActual = ?,
                    FechaActualizacion = SYSDATETIME()
                WHERE PuestoID = ?
                """,
                estado,
                puesto_id
            )

            cantidad += 1

        conexion.commit()

        return cantidad

    except Exception:
        conexion.rollback()
        raise

    finally:
        conexion.close()


# ============================================================
# FUNCIÓN 4: CONSULTAR TOTAL DE DETECCIONES
# ============================================================

def consultar_total_detecciones():
    """Consulta el total de detecciones almacenadas."""

    conexion = obtener_conexion_sqlserver()

    try:
        cursor = conexion.cursor()

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM dbo.Detecciones
            """
        )

        return int(cursor.fetchone()[0])

    finally:
        conexion.close()


# ============================================================
# FUNCIÓN 5: CONSULTAR DETECCIONES POR EJECUCIÓN
# ============================================================

def consultar_detecciones_ejecucion(ejecucion_id):
    """
    Consulta cuántas detecciones pertenecen
    a una ejecución determinada.
    """

    conexion = obtener_conexion_sqlserver()

    try:
        cursor = conexion.cursor()

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM dbo.Detecciones
            WHERE EjecucionID = ?
            """,
            ejecucion_id
        )

        return int(cursor.fetchone()[0])

    finally:
        conexion.close()
