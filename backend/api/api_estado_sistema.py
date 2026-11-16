
# ============================================================
# SMARTPARKING AI - APLICACIÓN PRINCIPAL FASTAPI
# Archivo: api_estado_sistema.py
# ============================================================

from datetime import datetime
from fastapi import FastAPI

# Routers independientes de cada módulo.
from backend.api.api_consultar_puestos import (
    router as router_consultar_puestos
)
from backend.api.api_gestion_puestos import (
    router as router_gestion_puestos
)
from backend.api.api_gestion_parqueaderos import (
    router as router_parqueaderos
)
from backend.api.api_gestion_camaras import (
    router as router_camaras
)
from backend.api.api_consultar_detecciones import (
    router as router_detecciones
)
from backend.api.api_consultar_ejecuciones import (
    router as router_ejecuciones
)
from backend.api.api_ocupacion_actual import (
    router as router_ocupacion_actual
)
from backend.api.api_registrar_analisis_cnn import (
    router as router_registrar_analisis_cnn
)

# NUEVO: Consulta de modelos y métricas de evaluación.
from backend.api.api_consultar_modelos import (
    router as router_modelos
)


# Instancia principal de la API.
api = FastAPI(
    title="SmartParking AI API",
    description="API de gestión inteligente de parqueaderos",
    version="1.0.0"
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

# NUEVO: Modelos de IA y evaluaciones.
api.include_router(router_modelos)


# ============================================================
# ENDPOINT 01: INFORMACIÓN GENERAL DEL SISTEMA
# GET /
# ============================================================

@api.get("/")
def informacion_sistema():
    """Devuelve información general del backend."""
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
    """Comprueba que el servicio FastAPI responde."""
    return {
        "estado": "OK",
        "servicio": "SmartParking AI Backend",
        "fecha": datetime.now().isoformat()
    }
