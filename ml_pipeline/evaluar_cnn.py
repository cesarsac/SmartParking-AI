
"""
SMARTPARKING AI
Módulo: Evaluación del modelo CNN

Responsabilidades:
1. Cargar el modelo CNN entrenado.
2. Recuperar las imágenes de validación.
3. Realizar predicciones LIBRE / OCUPADO.
4. Calcular métricas de clasificación.
5. Identificar imágenes clasificadas incorrectamente.
"""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml_pipeline.modelos.cnn_puestos import ClasificadorPuestos


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_MODELO = RAIZ / "ml_pipeline" / "modelos" / "cnn_puestos.pt"
RUTA_CSV = RAIZ / "datalake" / "dataset" / "etiquetas.csv"
RUTA_IMAGENES = RAIZ / "datalake" / "dataset" / "imagenes"

CLASES = {0: "LIBRE", 1: "OCUPADO"}


# ============================================================
# FUNCIÓN 1: CARGAR MODELO
# ============================================================

def cargar_modelo():
    """Carga los pesos del modelo entrenado."""

    dispositivo = torch.device("cpu")

    checkpoint = torch.load(
        RUTA_MODELO,
        map_location=dispositivo,
        weights_only=True
    )

    modelo = ClasificadorPuestos().to(dispositivo)

    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.eval()

    return modelo, checkpoint


# ============================================================
# FUNCIÓN 2: PREPROCESAR IMAGEN
# ============================================================

def preparar_imagen(ruta):
    """Aplica el mismo preprocesamiento del entrenamiento."""

    with Image.open(ruta) as imagen:
        imagen = imagen.convert("RGB")
        imagen = imagen.resize((96, 96))
        datos = np.asarray(imagen, dtype=np.float32).copy()

    tensor = torch.from_numpy(
        datos.transpose(2, 0, 1)
    ) / 255.0

    tensor = (tensor - 0.5) / 0.5

    return tensor.unsqueeze(0)


# ============================================================
# FUNCIÓN 3: OBTENER IMÁGENES DE VALIDACIÓN
# ============================================================

def cargar_validacion(checkpoint):
    """Recupera únicamente los puestos reservados para validar."""

    puestos_validacion = set(
        checkpoint["puesto_validacion"]
    )

    with RUTA_CSV.open(
        "r", encoding="utf-8-sig", newline=""
    ) as archivo:
        registros = list(csv.DictReader(archivo))

    return [
        registro
        for registro in registros
        if registro["Puesto"] in puestos_validacion
        and registro["Etiqueta"].strip() in ("0", "1")
    ]


# ============================================================
# FUNCIÓN 4: CALCULAR MÉTRICAS
# ============================================================

def calcular_metricas(reales, predicciones):
    """Calcula la matriz de confusión y métricas por clase."""

    matriz = np.zeros((2, 2), dtype=int)

    for real, prediccion in zip(reales, predicciones):
        matriz[real, prediccion] += 1

    total = matriz.sum()
    accuracy = np.trace(matriz) / total

    print("\nMATRIZ DE CONFUSIÓN")
    print("-----------------------------------------")
    print("                  PREDICCIÓN")
    print("                 LIBRE  OCUPADO")
    print(f"REAL LIBRE       {matriz[0, 0]:5d}  {matriz[0, 1]:7d}")
    print(f"REAL OCUPADO     {matriz[1, 0]:5d}  {matriz[1, 1]:7d}")

    print("\nMÉTRICAS POR CLASE")
    print("-----------------------------------------")

    for clase in (0, 1):
        vp = matriz[clase, clase]
        fp = matriz[:, clase].sum() - vp
        fn = matriz[clase, :].sum() - vp

        precision = vp / (vp + fp) if vp + fp else 0
        recall = vp / (vp + fn) if vp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        print(
            f"{CLASES[clase]} | "
            f"Precision: {precision:.2%} | "
            f"Recall: {recall:.2%} | "
            f"F1-score: {f1:.2%}"
        )

    print(f"\nACCURACY GENERAL: {accuracy:.2%}")


# ============================================================
# FUNCIÓN 5: EVALUAR CNN
# ============================================================

def evaluar_cnn():
    modelo, checkpoint = cargar_modelo()
    registros = cargar_validacion(checkpoint)

    if not registros:
        raise RuntimeError("No hay imágenes para validar.")

    reales = []
    predicciones = []
    errores = []

    print("\nSMARTPARKING AI - EVALUACIÓN CNN")
    print("-----------------------------------------")
    print(f"Época del modelo: {checkpoint['epoca']}")
    print(f"Puestos de validación: {checkpoint['puesto_validacion']}")
    print(f"Imágenes de validación: {len(registros)}")

    with torch.no_grad():
        for registro in registros:
            ruta = RUTA_IMAGENES / registro["Archivo"]

            imagen = preparar_imagen(ruta)
            salida = modelo(imagen)

            prediccion = int(salida.argmax(dim=1).item())
            real = int(registro["Etiqueta"])

            reales.append(real)
            predicciones.append(prediccion)

            if prediccion != real:
                errores.append({
                    "Archivo": registro["Archivo"],
                    "Puesto": registro["Puesto"],
                    "Real": CLASES[real],
                    "Prediccion": CLASES[prediccion]
                })

    calcular_metricas(reales, predicciones)

    print("\nIMÁGENES CLASIFICADAS INCORRECTAMENTE")
    print("-----------------------------------------")

    if not errores:
        print("No se encontraron errores.")
    else:
        for error in errores:
            print(
                f"{error['Archivo']} | "
                f"Puesto: {error['Puesto']} | "
                f"Real: {error['Real']} | "
                f"Predicción: {error['Prediccion']}"
            )


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":
    evaluar_cnn()
