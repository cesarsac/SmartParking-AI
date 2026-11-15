
"""
SMARTPARKING AI
Módulo: Sincronización de puestos con SQL Server.

Lee los puestos definidos en puestos_demo.json y:
1. Actualiza las coordenadas de puestos existentes.
2. Inserta los puestos faltantes.
3. Conserva los registros ajenos a la configuración.
4. Ejecuta todos los cambios en una transacción.
"""

import json

from ml_pipeline.generar_dataset import cargar_puestos
from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver,
)


PARQUEADERO_ID = 2
CAMARA_ID = 2


def sincronizar_puestos():
    configuracion = cargar_puestos()
    puestos = configuracion["Puestos"]

    conexion = obtener_conexion_sqlserver()
    conexion.autocommit = False

    actualizados = 0
    insertados = 0

    try:
        cursor = conexion.cursor()

        # Verificar que la cámara pertenece al parqueadero.
        cursor.execute(
            """
            SELECT COUNT(*)
            FROM Camaras
            WHERE CamaraID = ?
              AND ParqueaderoID = ?
            """,
            CAMARA_ID,
            PARQUEADERO_ID,
        )

        if cursor.fetchone()[0] != 1:
            raise ValueError(
                "La cámara no pertenece al parqueadero indicado."
            )

        print("\nSMARTPARKING AI - SINCRONIZACIÓN SQL SERVER")
        print("------------------------------------------")
        print(f"Puestos configurados: {len(puestos)}")

        for puesto in puestos:
            codigo = puesto["Codigo"]

            coordenadas = json.dumps(
                puesto["Coordenadas"],
                separators=(",", ":"),
            )

            cursor.execute(
                """
                SELECT PuestoID
                FROM Puestos WITH (UPDLOCK, HOLDLOCK)
                WHERE ParqueaderoID = ?
                  AND CamaraID = ?
                  AND Codigo = ?
                """,
                PARQUEADERO_ID,
                CAMARA_ID,
                codigo,
            )

            existentes = cursor.fetchall()

            if len(existentes) > 1:
                raise ValueError(
                    f"Existen puestos duplicados: {codigo}"
                )

            if existentes:
                cursor.execute(
                    """
                    UPDATE Puestos
                    SET CoordenadasJSON = ?,
                        Activo = 1,
                        FechaActualizacion = SYSDATETIME()
                    WHERE PuestoID = ?
                    """,
                    coordenadas,
                    existentes[0][0],
                )

                actualizados += 1
                print(f"ACTUALIZADO: {codigo}")

            else:
                cursor.execute(
                    """
                    INSERT INTO Puestos (
                        ParqueaderoID,
                        CamaraID,
                        Codigo,
                        CoordenadasJSON,
                        EstadoActual,
                        Activo,
                        FechaActualizacion
                    )
                    VALUES (?, ?, ?, ?, 'DESCONOCIDO', 1,
                            SYSDATETIME())
                    """,
                    PARQUEADERO_ID,
                    CAMARA_ID,
                    codigo,
                    coordenadas,
                )

                insertados += 1
                print(f"INSERTADO: {codigo}")

        # Verificar el resultado antes de confirmar cambios.
        codigos = [puesto["Codigo"] for puesto in puestos]

        marcadores = ",".join("?" for _ in codigos)

        cursor.execute(
            f"""
            SELECT COUNT(*)
            FROM Puestos
            WHERE ParqueaderoID = ?
              AND CamaraID = ?
              AND Activo = 1
              AND Codigo IN ({marcadores})
            """,
            PARQUEADERO_ID,
            CAMARA_ID,
            *codigos,
        )

        total = cursor.fetchone()[0]

        if total != len(puestos):
            raise RuntimeError(
                "La cantidad de puestos sincronizados "
                "no coincide con la configuración."
            )

        conexion.commit()

        print("------------------------------------------")
        print("Sincronización finalizada correctamente.")
        print(f"Actualizados: {actualizados}")
        print(f"Insertados: {insertados}")
        print(f"Total sincronizado: {total}")

    except Exception:
        conexion.rollback()
        print("Error: se revirtieron los cambios.")
        raise

    finally:
        conexion.close()


if __name__ == "__main__":
    sincronizar_puestos()
