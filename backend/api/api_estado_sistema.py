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

# Instancia principal de la API.
api = FastAPI(
    title="SmartParking AI API",
    description="API de gestión inteligente de parqueaderos",
    version="1.0.0"
)

# Registro de endpoints.
# Cada router se incluye una única vez.
api.include_router(router_consultar_puestos)
api.include_router(router_gestion_puestos)
api.include_router(router_parqueaderos)
api.include_router(router_camaras)


# ============================================================
# ENDPOINT: INFORMACIÓN GENERAL DEL SISTEMA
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
# ENDPOINT: ESTADO DEL SERVICIO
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
