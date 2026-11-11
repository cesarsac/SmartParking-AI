from fastapi import FastAPI
from datetime import datetime

api = FastAPI(
    title="SmartParking AI API",
    description="API de gestión inteligente de parqueaderos",
    version="1.0.0"
)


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
