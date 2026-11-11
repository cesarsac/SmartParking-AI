from fastapi import FastAPI
from datetime import datetime
from backend.api.api_consultar_puestos import router as router_puestos
from backend.api.api_gestion_parqueaderos import router as router_parqueaderos
from backend.api.api_gestion_camaras import router as router_camaras
from backend.api.api_gestion_puestos import router as router_puestos

api = FastAPI(
    title="SmartParking AI API",
    description="API de gestión inteligente de parqueaderos",
    version="1.0.0"
)

api.include_router(router_puestos)
api.include_router(router_parqueaderos)
api.include_router(router_camaras)
api.include_router(router_puestos)

@api.get("/")
def informacion_sistema():
    return {
        "proyecto": "SmartParking AI",
        "estado": "Backend funcionando",
        "version": "1.0.0"
    }


@api.get("/api/estado")
def consultar_estado_sistema():
    return {
        "estado": "OK",
        "servicio": "SmartParking AI Backend",
        "fecha": datetime.now().isoformat()
    }
