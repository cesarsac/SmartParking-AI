
"""
SMARTPARKING AI
Módulo: Sincronización de puestos con SQL Server.

- Lee los puestos del JSON correspondiente al video.
- Inserta puestos nuevos.
- Actualiza únicamente puestos modificados.
- Conserva registros ajenos a la configuración.
- Ejecuta los cambios dentro de una transacción.
"""

import json

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

RUTA_JSON = (
    RAIZ / "datalake" / "resultados" / "puestos_demo1.json"
)

def cargar_puestos():
    with RUTA_JSON.open("r", encoding="utf-8-sig") as archivo:
        configuracion = json.load(archivo)

    if configuracion.get("Video") != "demo1.mp4":
        raise ValueError(
            "El JSON no corresponde al video demo1.mp4."
        )

    return configuracion

from backend.base_datos.conexion_sqlserver import (
    obtener_conexion_sqlserver,
)

PARQUEADERO_ID = 2
CAMARA_ID = 2


def sincronizar_puestos():
    configuracion = cargar_puestos()
    puestos = configuracion["Puestos"]

    if not puestos:
        raise ValueError("No hay puestos para sincronizar.")

    codigos = [str(p["Codigo"]) for p in puestos]

    if len(codigos) != len(set(codigos)):
        raise ValueError(
            "La configuración contiene códigos duplicados."
        )

    conexion = obtener_conexion_sqlserver()
    conexion.autocommit = False

    insertados = 0
    actualizados = 0
    sin_cambios = 0

    try:
        cursor = conexion.cursor()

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
            codigo = str(puesto["Codigo"])

            coordenadas_nuevas = puesto["Coordenadas"]

            if (
                not isinstance(coordenadas_nuevas, list)
                or len(coordenadas_nuevas) != 4
                or any(
                    not isinstance(punto, list)
                    or len(punto) != 2
                    or any(
                        not isinstance(valor, (int, float))
                        or isinstance(valor, bool)
                        for valor in punto
                    )
                    for punto in coordenadas_nuevas
                )
            ):
                raise ValueError(
                    f"Coordenadas inválidas para {codigo}."
                )

            coordenadas_json = json.dumps(
                coordenadas_nuevas,
                separators=(",", ":"),
            )

            cursor.execute(
                """
                SELECT
                    PuestoID,
                    CoordenadasJSON,
                    Activo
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

            if not existentes:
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
                    VALUES (
                        ?, ?, ?, ?,
                        'DESCONOCIDO',
                        1,
                        SYSDATETIME()
                    )
                    """,
                    PARQUEADERO_ID,
                    CAMARA_ID,
                    codigo,
                    coordenadas_json,
                )

                insertados += 1
                print(f"INSERTADO: {codigo}")
                continue

            existente = existentes[0]
            puesto_id = existente[0]
            coordenadas_actuales = existente[1]
            activo = existente[2]

            try:
                coordenadas_actuales = json.loads(
                    coordenadas_actuales
                )
            except (TypeError, ValueError):
                coordenadas_actuales = None

            if (
                coordenadas_actuales == coordenadas_nuevas
                and activo == 1
            ):
                sin_cambios += 1
                print(f"SIN CAMBIOS: {codigo}")
                continue

            cursor.execute(
                """
                UPDATE Puestos
                SET CoordenadasJSON = ?,
                    Activo = 1,
                    FechaActualizacion = SYSDATETIME()
                WHERE PuestoID = ?
                """,
                coordenadas_json,
                puesto_id,
            )

            actualizados += 1
            print(f"ACTUALIZADO: {codigo}")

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
                "La cantidad sincronizada no coincide "
                "con la configuración."
            )

        conexion.commit()

        print("------------------------------------------")
        print("Sincronización finalizada correctamente.")
        print(f"Sin cambios: {sin_cambios}")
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
