"""Cliente HTTP para registrar el análisis CNN mediante FastAPI."""
import os
from pathlib import Path

import requests

# En Docker: BACKEND_URL=http://backend:8000
# En ejecución local: http://127.0.0.1:8000
URL_API = os.getenv(
    "BACKEND_URL",
    os.getenv("SMARTPARKING_API_URL", "http://127.0.0.1:8000"),
).rstrip("/")


def _solicitar(metodo, ruta, datos):
    try:
        respuesta = requests.request(
            metodo, f"{URL_API}{ruta}", json=datos, timeout=30
        )
        respuesta.raise_for_status()
        return respuesta.json()
    except requests.RequestException as error:
        detalle = ""
        if getattr(error, "response", None) is not None:
            detalle = f" | Respuesta: {error.response.text[:600]}"
        raise RuntimeError(
            f"Error al comunicarse con FastAPI ({metodo} {ruta}): {error}{detalle}"
        ) from error


def iniciar_ejecucion(nombre_video):
    respuesta = _solicitar(
        "POST", "/api/analisis-cnn/ejecuciones",
        {"nombre_video": Path(str(nombre_video)).name},
    )
    return int(respuesta["ejecucion_id"])


def registrar_detecciones(resultados, numero_fotograma, modelo_id=1, ejecucion_id=None):
    if not resultados:
        return 0
    if ejecucion_id is None:
        raise ValueError("Se requiere ejecucion_id para registrar detecciones mediante API.")
    respuesta = _solicitar(
        "POST", "/api/analisis-cnn/detecciones",
        {
            "resultados": resultados,
            "numero_fotograma": int(numero_fotograma),
            "modelo_id": int(modelo_id),
            "ejecucion_id": int(ejecucion_id),
        },
    )
    return int(respuesta["detecciones_insertadas"])


def finalizar_ejecucion(ejecucion_id, estado="FINALIZADO"):
    _solicitar(
        "PATCH", f"/api/analisis-cnn/ejecuciones/{int(ejecucion_id)}",
        {"estado": estado},
    )
