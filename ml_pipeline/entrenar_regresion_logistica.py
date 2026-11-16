
"""
SMARTPARKING AI
Módulo: Entrenamiento de Regresión Logística.

- Utiliza el mismo dataset de la CNN.
- Mantiene la misma separación por puestos.
- Entrena un clasificador de puestos LIBRES y OCUPADOS.
- Calcula métricas de validación.
- Guarda el modelo entrenado sin modificar la CNN.
"""

from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from ml_pipeline.entrenar_cnn import (
    IMAGENES,
    cargar_registros,
    separar_por_puesto,
)

RAIZ = Path(__file__).resolve().parents[1]

RUTA_MODELO = (
    RAIZ / "ml_pipeline" / "modelos"
    / "regresion_logistica_puestos.pkl"
)

TAMANO_IMAGEN = (96, 96)
SEMILLA = 42


def preparar_imagen(nombre_archivo):
    """Convierte una imagen RGB en un vector numérico."""

    ruta = IMAGENES / nombre_archivo

    with Image.open(ruta) as imagen:
        imagen = imagen.convert("RGB")
        imagen = imagen.resize(TAMANO_IMAGEN)
        datos = np.asarray(
            imagen, dtype=np.float32
        ).copy()

    datos = (datos / 255.0 - 0.5) / 0.5

    return datos.reshape(-1)


def preparar_dataset(registros):
    """Construye matrices de características y etiquetas."""

    caracteristicas = np.stack([
        preparar_imagen(registro["Archivo"])
        for registro in registros
    ])

    etiquetas = np.asarray([
        int(registro["Etiqueta"])
        for registro in registros
    ])

    return caracteristicas, etiquetas


def entrenar_regresion_logistica():

    registros = cargar_registros()

    puestos_validacion, entrenamiento, validacion = (
        separar_por_puesto(registros)
    )

    x_ent, y_ent = preparar_dataset(entrenamiento)
    x_val, y_val = preparar_dataset(validacion)

    print("\nSMARTPARKING AI - REGRESIÓN LOGÍSTICA")
    print("------------------------------------")
    print(f"Total imágenes: {len(registros)}")
    print(f"Entrenamiento: {len(entrenamiento)}")
    print(f"Validación: {len(validacion)}")
    print(f"Puestos de validación: {puestos_validacion}")
    print(f"Características por imagen: {x_ent.shape[1]}")

    modelo = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        random_state=SEMILLA,
    )

    print("\nEntrenando Regresión Logística...")
    modelo.fit(x_ent, y_ent)

    predicciones = modelo.predict(x_val)

    exactitud = accuracy_score(y_val, predicciones)
    precision = precision_score(
        y_val, predicciones, zero_division=0
    )
    sensibilidad = recall_score(
        y_val, predicciones, zero_division=0
    )
    f1 = f1_score(
        y_val, predicciones, zero_division=0
    )

    matriz = confusion_matrix(
        y_val, predicciones, labels=[0, 1]
    )

    print("\nRESULTADOS DE VALIDACIÓN")
    print("------------------------------------")
    print(f"Accuracy:  {exactitud:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {sensibilidad:.2%}")
    print(f"F1-score:  {f1:.2%}")
    print("\nMatriz de confusión [LIBRE, OCUPADO]:")
    print(matriz)

    RUTA_MODELO.parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump({
        "modelo": modelo,
        "clases": {"LIBRE": 0, "OCUPADO": 1},
        "tamano_imagen": TAMANO_IMAGEN,
        "puestos_validacion": puestos_validacion,
        "semilla": SEMILLA,
    }, RUTA_MODELO)

    print("\nEntrenamiento finalizado.")
    print(f"Modelo guardado en: {RUTA_MODELO}")


if __name__ == "__main__":
    entrenar_regresion_logistica()
