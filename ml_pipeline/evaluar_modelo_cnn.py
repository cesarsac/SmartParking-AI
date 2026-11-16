"""SmartParking AI | Evaluación de métricas del modelo CNN entrenado."""

import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from ml_pipeline.entrenar_cnn import (
    SALIDA,
    BATCH_SIZE,
    DatasetPuestos,
    cargar_registros,
    separar_por_puesto,
)
from ml_pipeline.modelos.cnn_puestos import ClasificadorPuestos


def division_segura(numerador: int, denominador: int) -> float:
    """Evita divisiones por cero al calcular métricas."""
    return numerador / denominador if denominador else 0.0


def calcular_metricas(reales: list[int], predichas: list[int]) -> dict:
    """Calcula métricas binarias considerando OCUPADO como clase positiva."""
    if len(reales) != len(predichas) or not reales:
        raise ValueError("Las predicciones y etiquetas deben tener igual longitud no vacía.")

    if any(valor not in (0, 1) for valor in reales + predichas):
        raise ValueError("Las etiquetas deben ser 0 (LIBRE) o 1 (OCUPADO).")

    verdaderos_positivos = sum(
        real == 1 and pred == 1
        for real, pred in zip(reales, predichas)
    )
    verdaderos_negativos = sum(
        real == 0 and pred == 0
        for real, pred in zip(reales, predichas)
    )
    falsos_positivos = sum(
        real == 0 and pred == 1
        for real, pred in zip(reales, predichas)
    )
    falsos_negativos = sum(
        real == 1 and pred == 0
        for real, pred in zip(reales, predichas)
    )

    total = len(reales)

    accuracy = (verdaderos_positivos + verdaderos_negativos) / total
    precision = division_segura(
        verdaderos_positivos,
        verdaderos_positivos + falsos_positivos,
    )
    recall = division_segura(
        verdaderos_positivos,
        verdaderos_positivos + falsos_negativos,
    )
    f1 = division_segura(2 * precision * recall, precision + recall)

    precision_libre = division_segura(
        verdaderos_negativos,
        verdaderos_negativos + falsos_negativos,
    )
    recall_libre = division_segura(
        verdaderos_negativos,
        verdaderos_negativos + falsos_positivos,
    )
    f1_libre = division_segura(
        2 * precision_libre * recall_libre,
        precision_libre + recall_libre,
    )

    return {
        "total_muestras": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "metricas_libre": {
            "precision": precision_libre,
            "recall": recall_libre,
            "f1_score": f1_libre,
        },
        "matriz_confusion": [
            [verdaderos_negativos, falsos_positivos],
            [falsos_negativos, verdaderos_positivos],
        ],
        "conteos": {
            "VP": verdaderos_positivos,
            "VN": verdaderos_negativos,
            "FP": falsos_positivos,
            "FN": falsos_negativos,
        },
    }


def evaluar_modelo() -> dict:
    """Carga el checkpoint y evalúa exclusivamente los puestos reservados."""
    if not SALIDA.is_file():
        raise FileNotFoundError(f"No existe el modelo: {SALIDA}")

    dispositivo = torch.device("cpu")
    checkpoint = torch.load(
        SALIDA,
        map_location=dispositivo,
        weights_only=True,
    )

    if checkpoint.get("clases") != {"LIBRE": 0, "OCUPADO": 1}:
        raise ValueError("El checkpoint no tiene las clases esperadas.")

    if checkpoint.get("tamano_imagen") != [96, 96]:
        raise ValueError("El tamaño de entrada del checkpoint es diferente.")

    normalizacion = checkpoint.get("normalizacion", {})
    if (
        normalizacion.get("media") != [0.5, 0.5, 0.5]
        or normalizacion.get("desviacion") != [0.5, 0.5, 0.5]
    ):
        raise ValueError("La normalización del checkpoint es diferente.")

    registros = cargar_registros()
    puestos, registros_ent, registros_val = separar_por_puesto(registros)

    if sorted(checkpoint.get("puesto_validacion", [])) != puestos:
        raise ValueError(
            "Los puestos de validación no coinciden con el checkpoint."
        )

    modelo = ClasificadorPuestos().to(dispositivo)
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo.eval()

    cargador = DataLoader(
        DatasetPuestos(registros_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    criterio = nn.CrossEntropyLoss()
    reales = []
    predichas = []
    perdida_acumulada = 0.0

    with torch.inference_mode():
        for imagenes, etiquetas in cargador:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)

            salidas = modelo(imagenes)
            perdida = criterio(salidas, etiquetas)

            perdida_acumulada += perdida.item() * etiquetas.size(0)

            reales.extend(etiquetas.cpu().tolist())
            predichas.extend(salidas.argmax(dim=1).cpu().tolist())

    metricas = calcular_metricas(reales, predichas)
    metricas.update({
        "modelo": "SmartParking CNN Puestos",
        "version": "1.0",
        "epoca": checkpoint.get("epoca"),
        "loss_validacion": perdida_acumulada / len(reales),
        "loss_checkpoint": checkpoint.get("loss_validacion"),
        "puestos_validacion": puestos,
        "muestras_entrenamiento": len(registros_ent),
        "dataset": "datalake/dataset/etiquetas.csv",
        "tipo_evaluacion": "VALIDACION",
    })

    return metricas


if __name__ == "__main__":
    resultado = evaluar_modelo()

    print("\nSMARTPARKING AI - EVALUACION CNN")
    print("--------------------------------")
    print(json.dumps(resultado, indent=4, ensure_ascii=False))
