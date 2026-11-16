
# ============================================================
# SMARTPARKING AI - APLICACIÓN PRINCIPAL FASTAPI
# Archivo: backend/api/api_estado_sistema.py
# ============================================================

from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI


# ============================================================
# IMPORTACIÓN DE ROUTERS
# ============================================================

# Gestión y consulta de puestos.
from backend.api.api_consultar_puestos import (
    router as router_consultar_puestos
)

from backend.api.api_gestion_puestos import (
    router as router_gestion_puestos
)

# Gestión de parqueaderos y cámaras.
from backend.api.api_gestion_parqueaderos import (
    router as router_parqueaderos
)

from backend.api.api_gestion_camaras import (
    router as router_camaras
)

# Consultas de detecciones y ejecuciones.
from backend.api.api_consultar_detecciones import (
    router as router_detecciones
)

from backend.api.api_consultar_ejecuciones import (
    router as router_ejecuciones
)

# Consulta de ocupación actual.
from backend.api.api_ocupacion_actual import (
    router as router_ocupacion_actual
)

# Registro de ejecuciones y detecciones CNN.
from backend.api.api_registrar_analisis_cnn import (
    router as router_registrar_analisis_cnn
)

# Consulta de modelos y métricas de evaluación.
from backend.api.api_consultar_modelos import (
    router as router_modelos
)

# Predicción de ocupación mediante CNN.
from backend.api.api_predecir_ocupacion import (
    router as router_predecir_ocupacion,
    cargar_modelo_prediccion
)


# ============================================================
# CICLO DE VIDA DE FASTAPI
# ============================================================

@asynccontextmanager
async def ciclo_vida_api(app: FastAPI):
    """
    Inicializa los recursos necesarios para FastAPI.

    Al iniciar:
    - Carga los pesos de la CNN entrenada.
    - Configura el modelo en modo evaluación.
    - Mantiene el modelo disponible para /predict.

    Al finalizar:
    - Termina el ciclo de vida de la aplicación.
    """

    print(
        "SmartParking AI - Iniciando backend FastAPI...",
        flush=True
    )

    cargar_modelo_prediccion()

    print(
        "SmartParking AI - Modelo CNN cargado correctamente.",
        flush=True
    )

    yield

    print(
        "SmartParking AI - Finalizando backend FastAPI.",
        flush=True
    )


# ============================================================
# INSTANCIA PRINCIPAL DE FASTAPI
# ============================================================

api = FastAPI(
    title="SmartParking AI API",
    description="API de gestión inteligente de parqueaderos",
    version="1.0.0",
    lifespan=ciclo_vida_api
)


# ============================================================
# REGISTRO DE ROUTERS
# ============================================================

# Gestión de parqueaderos, cámaras y puestos.
api.include_router(router_consultar_puestos)
api.include_router(router_gestion_puestos)
api.include_router(router_parqueaderos)
api.include_router(router_camaras)

# Procesamiento CNN, detecciones y ocupación.
api.include_router(router_detecciones)
api.include_router(router_ejecuciones)
api.include_router(router_ocupacion_actual)
api.include_router(router_registrar_analisis_cnn)

# Modelos de IA y evaluaciones.
api.include_router(router_modelos)

# Inferencia CNN mediante API.
# Endpoint: POST /predict
api.include_router(router_predecir_ocupacion)


# ============================================================
# ENDPOINT 01: INFORMACIÓN GENERAL DEL SISTEMA
# GET /
# ============================================================

@api.get("/")
def informacion_sistema():
    """
    Devuelve información general del backend.
    """

    return {
        "proyecto": "SmartParking AI",
        "estado": "Backend funcionando",
        "version": "1.0.0"
    }


# ============================================================
# ENDPOINT 02: ESTADO DEL SERVICIO
# GET /api/estado
# ============================================================

@api.get("/api/estado")
def consultar_estado_sistema():
    """
    Comprueba que el servicio FastAPI responde.
    """

    return {
        "estado": "OK",
        "servicio": "SmartParking AI Backend",
        "fecha": datetime.now().isoformat()
    }


# ============================================================
# ENDPOINT 03: VERIFICACIÓN DE SALUD
# GET /health
# ============================================================

@api.get("/health")
def verificar_salud():
    """
    Confirma que el backend está respondiendo.

    La carga del modelo CNN se realiza previamente
    durante el inicio de FastAPI.
    """

    return {
        "estado": "OK",
        "servicio": "SmartParking AI Backend",
        "modelo": "CNN inicializada"
    }
