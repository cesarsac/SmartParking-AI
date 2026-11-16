
"""
SMARTPARKING AI
Módulo: Evaluación comparativa de modelos.

Compara:
1. Red Neuronal Convolucional (CNN).
2. Regresión Logística.

Ambos modelos se evalúan con las mismas imágenes
de validación y las mismas métricas.

No modifica los modelos entrenados.
"""

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from ml_pipeline.modelos.cnn_puestos import ClasificadorPuestos

from ml_pipeline.entrenar_cnn import (
    DatasetPuestos,
    cargar_registros,
    separar_por_puesto,
)

from ml_pipeline.entrenar_regresion_logistica import (
    preparar_dataset,
    RUTA_MODELO as RUTA_REGRESION_LOGISTICA,
)


RAIZ = Path(__file__).resolve().parents[1]

RUTA_CNN = (
    RAIZ / "ml_pipeline" / "modelos" / "cnn_puestos.pt"
)


def calcular_metricas(etiquetas, predicciones):
    """Calcula métricas considerando OCUPADO como clase positiva."""

    return {
        "Accuracy": accuracy_score(etiquetas, predicciones),
        "Precision": precision_score(
            etiquetas, predicciones, zero_division=0
        ),
        "Recall": recall_score(
            etiquetas, predicciones, zero_division=0
        ),
        "F1-score": f1_score(
            etiquetas, predicciones, zero_division=0
        ),
        "Matriz": confusion_matrix(
            etiquetas, predicciones, labels=[0, 1]
        ),
    }


def evaluar_cnn(registros):
    """Carga la CNN entrenada y realiza las predicciones."""

    checkpoint = torch.load(
        RUTA_CNN,
        map_location="cpu",
        weights_only=True,
    )

    modelo = ClasificadorPuestos()
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.eval()

    dataset = DatasetPuestos(registros)

    etiquetas = []
    predicciones = []

    with torch.no_grad():
        for indice in range(len(dataset)):
            imagen, etiqueta = dataset[indice]

            salida = modelo(imagen.unsqueeze(0))
            prediccion = salida.argmax(dim=1).item()

            etiquetas.append(int(etiqueta.item()))
            predicciones.append(int(prediccion))

    return (
        np.asarray(etiquetas),
        np.asarray(predicciones),
        checkpoint,
    )


def evaluar_regresion_logistica(registros):
    """Carga el modelo de Regresión Logística."""

    datos_modelo = joblib.load(RUTA_REGRESION_LOGISTICA)

    modelo = datos_modelo["modelo"]

    caracteristicas, etiquetas = preparar_dataset(registros)

    predicciones = modelo.predict(caracteristicas)

    return (
        etiquetas,
        predicciones,
        datos_modelo,
    )


def mostrar_resultados(nombre, metricas):
    print(f"\n{nombre}")
    print("----------------------------------------")

    for metrica in (
        "Accuracy", "Precision", "Recall", "F1-score"
    ):
        print(f"{metrica:12}: {metricas[metrica]:.2%}")

    print("\nMatriz de confusión [LIBRE, OCUPADO]:")
    print(metricas["Matriz"])


def evaluar_modelos():

    if not RUTA_CNN.is_file():
        raise FileNotFoundError(RUTA_CNN)

    if not RUTA_REGRESION_LOGISTICA.is_file():
        raise FileNotFoundError(RUTA_REGRESION_LOGISTICA)

    registros = cargar_registros()

    puestos_validacion, _, registros_val = (
        separar_por_puesto(registros)
    )

    etiquetas_cnn, predicciones_cnn, checkpoint = (
        evaluar_cnn(registros_val)
    )

    etiquetas_rl, predicciones_rl, datos_rl = (
        evaluar_regresion_logistica(registros_val)
    )

    # Comprobar que ambos modelos utilizan las mismas
    # etiquetas y el mismo conjunto de validación.
    if not np.array_equal(etiquetas_cnn, etiquetas_rl):
        raise RuntimeError(
            "Las etiquetas de validación no coinciden."
        )

    if set(checkpoint["puesto_validacion"]) != set(
        puestos_validacion
    ):
        raise RuntimeError(
            "Los puestos de validación de la CNN "
            "no coinciden con los actuales."
        )

    if set(datos_rl["puestos_validacion"]) != set(
        puestos_validacion
    ):
        raise RuntimeError(
            "Los puestos de validación de Regresión "
            "Logística no coinciden con los actuales."
        )

    metricas_cnn = calcular_metricas(
        etiquetas_cnn, predicciones_cnn
    )

    metricas_rl = calcular_metricas(
        etiquetas_rl, predicciones_rl
    )

    print("\nSMARTPARKING AI - COMPARACIÓN DE MODELOS")
    print("========================================")
    print(f"Imágenes evaluadas: {len(registros_val)}")
    print(f"Puestos de validación: {puestos_validacion}")
    print(f"CNN entrenada: época {checkpoint['epoca']}")

    mostrar_resultados("CNN", metricas_cnn)
    mostrar_resultados("REGRESIÓN LOGÍSTICA", metricas_rl)

    print("\nCOMPARACIÓN GENERAL")
    print("========================================")
    print(
        f"{'Métrica':<15}"
        f"{'CNN':>12}"
        f"{'Regresión Logística':>22}"
    )
    print("-" * 49)

    for nombre in (
        "Accuracy", "Precision", "Recall", "F1-score"
    ):
        print(
            f"{nombre:<15}"
            f"{metricas_cnn[nombre]:>11.2%}"
            f"{metricas_rl[nombre]:>22.2%}"
        )

    print("\nEvaluación finalizada correctamente.")


if __name__ == "__main__":
    evaluar_modelos()
