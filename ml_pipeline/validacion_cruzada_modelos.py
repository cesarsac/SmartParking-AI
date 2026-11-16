
"""
SMARTPARKING AI
Módulo: Validación cruzada de CNN y Regresión Logística.

Funcionalidades:
- Utiliza GroupKFold con 5 particiones.
- Separa las imágenes por puesto.
- Entrena ambos modelos en cada partición.
- Calcula Accuracy, Precision, Recall y F1-score.
- Genera matrices de confusión acumuladas.
- Calcula promedios y desviaciones estándar.
- Guarda los resultados en JSON para Streamlit.
- No sobrescribe los modelos existentes.
"""

import gc
import json
import random

from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader

from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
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
    EPOCAS,
    BATCH_SIZE,
    TASA_APRENDIZAJE,
    SEMILLA,
)

from ml_pipeline.entrenar_regresion_logistica import (
    preparar_dataset,
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

NUMERO_PARTICIONES = 5

RAIZ = Path(__file__).resolve().parents[1]

RUTA_RESULTADOS_EVALUACION = (
    RAIZ
    / "datalake"
    / "resultados"
    / "evaluacion_modelos.json"
)

METRICAS = (
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
)


# ============================================================
# FUNCIÓN 1: CALCULAR MÉTRICAS
# ============================================================

def calcular_metricas(reales, predichos):
    """
    Calcula las métricas de clasificación binaria.

    Clases:
    0 = LIBRE
    1 = OCUPADO

    La clase positiva es OCUPADO.
    """

    return {
        "Accuracy": float(
            accuracy_score(reales, predichos)
        ),
        "Precision": float(
            precision_score(
                reales,
                predichos,
                zero_division=0,
            )
        ),
        "Recall": float(
            recall_score(
                reales,
                predichos,
                zero_division=0,
            )
        ),
        "F1-score": float(
            f1_score(
                reales,
                predichos,
                zero_division=0,
            )
        ),
    }


# ============================================================
# FUNCIÓN 2: EVALUAR CNN EN UNA PARTICIÓN
# ============================================================

def evaluar_cnn_particion(
    entrenamiento,
    validacion,
    numero,
):
    """
    Entrena una CNN nueva para la partición indicada.

    El modelo se mantiene en memoria y no se guarda
    sobre cnn_puestos.pt.
    """

    random.seed(SEMILLA + numero)
    np.random.seed(SEMILLA + numero)
    torch.manual_seed(SEMILLA + numero)

    modelo = ClasificadorPuestos()

    criterio = nn.CrossEntropyLoss()

    optimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=TASA_APRENDIZAJE,
    )

    cargador_entrenamiento = DataLoader(
        DatasetPuestos(entrenamiento),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    # Entrenamiento de la partición.
    for epoca in range(EPOCAS):

        modelo.train()

        for imagenes, etiquetas in cargador_entrenamiento:

            optimizador.zero_grad()

            salidas = modelo(imagenes)

            perdida = criterio(
                salidas,
                etiquetas,
            )

            perdida.backward()

            optimizador.step()

    # Evaluación con imágenes no utilizadas
    # durante el entrenamiento de esta partición.
    modelo.eval()

    dataset_validacion = DatasetPuestos(validacion)

    reales = []
    predichos = []

    with torch.no_grad():

        for indice in range(len(dataset_validacion)):

            imagen, etiqueta = dataset_validacion[indice]

            salida = modelo(
                imagen.unsqueeze(0)
            )

            reales.append(
                int(etiqueta.item())
            )

            predichos.append(
                int(
                    salida.argmax(dim=1).item()
                )
            )

    # Liberar recursos.
    del modelo
    del optimizador
    del cargador_entrenamiento

    gc.collect()

    return reales, predichos


# ============================================================
# FUNCIÓN 3: EVALUAR REGRESIÓN LOGÍSTICA
# ============================================================

def evaluar_regresion_particion(
    entrenamiento,
    validacion,
):
    """
    Entrena una Regresión Logística nueva
    y evalúa la partición correspondiente.

    No modifica el modelo guardado previamente.
    """

    x_ent, y_ent = preparar_dataset(entrenamiento)

    x_val, y_val = preparar_dataset(validacion)

    modelo = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        random_state=SEMILLA,
    )

    modelo.fit(
        x_ent,
        y_ent,
    )

    predicciones = modelo.predict(x_val)

    return (
        y_val.tolist(),
        predicciones.tolist(),
    )


# ============================================================
# FUNCIÓN 4: GENERAR RESUMEN DE MODELOS
# ============================================================

def generar_resumen_modelos(
    resultados,
    matrices,
):
    """
    Calcula las métricas promedio y su desviación
    estándar para cada modelo.

    Convierte las matrices de confusión a listas
    compatibles con JSON.
    """

    resumen_modelos = {}

    for nombre, evaluaciones in resultados.items():

        resumen_modelos[nombre] = {
            "Promedios": {},
            "Desviaciones": {},
            "MatrizConfusion": matrices[nombre].tolist(),
        }

        for metrica in METRICAS:

            valores = [
                evaluacion[metrica]
                for evaluacion in evaluaciones
            ]

            resumen_modelos[nombre]["Promedios"][metrica] = float(
                np.mean(valores)
            )

            resumen_modelos[nombre]["Desviaciones"][metrica] = float(
                np.std(valores)
            )

    return resumen_modelos


# ============================================================
# FUNCIÓN 5: GUARDAR RESULTADOS EN JSON
# ============================================================

def guardar_resultados_evaluacion(evaluacion):
    """
    Guarda la última evaluación en un archivo JSON.

    El archivo se reemplaza cuando se ejecuta
    una nueva validación cruzada.
    """

    RUTA_RESULTADOS_EVALUACION.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    RUTA_RESULTADOS_EVALUACION.write_text(
        json.dumps(
            evaluacion,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return RUTA_RESULTADOS_EVALUACION


# ============================================================
# FUNCIÓN 6: EJECUTAR VALIDACIÓN CRUZADA
# ============================================================

def ejecutar_validacion_cruzada():
    """
    Ejecuta la validación cruzada completa.

    Retorna un diccionario con los resultados
    de ambas arquitecturas para su uso en Streamlit.
    """

    registros = cargar_registros()

    grupos = np.asarray([
        registro["Puesto"]
        for registro in registros
    ])

    etiquetas = np.asarray([
        int(registro["Etiqueta"])
        for registro in registros
    ])

    puestos_unicos = sorted(set(grupos))

    if len(puestos_unicos) < NUMERO_PARTICIONES:
        raise ValueError(
            "No hay suficientes puestos para ejecutar "
            "la validación cruzada."
        )

    particiones = GroupKFold(
        n_splits=NUMERO_PARTICIONES
    )

    resultados = {
        "CNN": [],
        "Regresion_Logistica": [],
    }

    matrices = {
        "CNN": np.zeros((2, 2), dtype=int),
        "Regresion_Logistica": np.zeros((2, 2), dtype=int),
    }

    detalle_particiones = []

    print("\nSMARTPARKING AI - VALIDACIÓN CRUZADA")
    print("======================================")
    print(f"Imágenes: {len(registros)}")
    print(f"Puestos: {len(puestos_unicos)}")
    print(f"Particiones: {NUMERO_PARTICIONES}")
    print(f"Épocas CNN por partición: {EPOCAS}")

    # --------------------------------------------------------
    # PROCESAR LAS CINCO PARTICIONES
    # --------------------------------------------------------

    for numero, (indices_ent, indices_val) in enumerate(
        particiones.split(
            registros,
            etiquetas,
            grupos,
        ),
        start=1,
    ):

        entrenamiento = [
            registros[i]
            for i in indices_ent
        ]

        validacion = [
            registros[i]
            for i in indices_val
        ]

        puestos_val = sorted({
            registro["Puesto"]
            for registro in validacion
        })

        detalle_particion = {
            "Particion": numero,
            "PuestosValidacion": puestos_val,
            "ImagenesEntrenamiento": len(entrenamiento),
            "ImagenesValidacion": len(validacion),
            "Metricas": {},
        }

        print(
            f"\nPARTICIÓN {numero}/{NUMERO_PARTICIONES}"
        )
        print("--------------------------------------")
        print(f"Puestos validación: {puestos_val}")
        print(f"Entrenamiento: {len(entrenamiento)}")
        print(f"Validación: {len(validacion)}")

        # ----------------------------------------------------
        # EVALUAR LOS DOS MODELOS
        # ----------------------------------------------------

        evaluaciones = (
            (
                "CNN",
                lambda: evaluar_cnn_particion(
                    entrenamiento,
                    validacion,
                    numero,
                ),
            ),
            (
                "Regresion_Logistica",
                lambda: evaluar_regresion_particion(
                    entrenamiento,
                    validacion,
                ),
            ),
        )

        for nombre, funcion in evaluaciones:

            reales, predichos = funcion()

            metricas = calcular_metricas(
                reales,
                predichos,
            )

            resultados[nombre].append(metricas)

            detalle_particion["Metricas"][nombre] = {
                metrica: float(valor)
                for metrica, valor in metricas.items()
            }

            matrices[nombre] += confusion_matrix(
                reales,
                predichos,
                labels=[0, 1],
            )

            print(
                f"{nombre}: "
                f"Accuracy={metricas['Accuracy']:.2%} | "
                f"Precision={metricas['Precision']:.2%} | "
                f"Recall={metricas['Recall']:.2%} | "
                f"F1={metricas['F1-score']:.2%}"
            )

        detalle_particiones.append(
            detalle_particion
        )

    # --------------------------------------------------------
    # GENERAR RESUMEN FINAL
    # --------------------------------------------------------

    resumen_modelos = generar_resumen_modelos(
        resultados,
        matrices,
    )

    print("\nRESULTADOS PROMEDIO")
    print("======================================")

    for nombre, informacion in resumen_modelos.items():

        print(f"\n{nombre}")

        for metrica in METRICAS:

            promedio = informacion["Promedios"][metrica]

            desviacion = informacion["Desviaciones"][metrica]

            print(
                f"{metrica}: "
                f"{promedio:.2%} "
                f"(desviación: {desviacion:.2%})"
            )

        print("Matriz de confusión acumulada:")

        print(
            matrices[nombre]
        )

    # --------------------------------------------------------
    # ESTRUCTURAR RESULTADOS PARA STREAMLIT
    # --------------------------------------------------------

    evaluacion = {
        "FechaEvaluacion": datetime.now().isoformat(
            timespec="seconds"
        ),
        "TotalImagenes": len(registros),
        "TotalPuestos": len(puestos_unicos),
        "NumeroParticiones": NUMERO_PARTICIONES,
        "EpocasCNN": EPOCAS,
        "Particiones": detalle_particiones,
        "Modelos": resumen_modelos,
    }

    # --------------------------------------------------------
    # GUARDAR RESULTADOS
    # --------------------------------------------------------

    ruta_guardada = guardar_resultados_evaluacion(
        evaluacion
    )

    print("\nValidación cruzada finalizada.")

    print(
        f"Resultados guardados en: {ruta_guardada}"
    )

    return evaluacion


# ============================================================
# EJECUCIÓN DIRECTA
# ============================================================

if __name__ == "__main__":
    ejecutar_validacion_cruzada()
