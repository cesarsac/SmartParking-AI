
"""
SMARTPARKING AI
Módulo: Evaluación independiente de la CNN.

Evalúa el modelo CNN ya entrenado utilizando las
imágenes estabilizadas y etiquetadas de demo1.mp4.

No entrena ni modifica el modelo.
No modifica las etiquetas originales.
No utiliza SQL Server.
"""

import csv
import json
from datetime import datetime
from pathlib import Path

from ml_pipeline.inferir_puestos import (
    cargar_modelo,
    clasificar_imagen,
)


# ============================================================
# CONFIGURACIÓN DE RUTAS
# ============================================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_DATASET = (
    RAIZ / "datalake" / "dataset_evaluacion_demo1"
)

RUTA_IMAGENES = RUTA_DATASET / "imagenes"
RUTA_ETIQUETAS = RUTA_DATASET / "etiquetas.csv"

RUTA_RESULTADOS = (
    RAIZ / "datalake" / "resultados"
)

RUTA_JSON = (
    RUTA_RESULTADOS / "evaluacion_video_independiente.json"
)


# ============================================================
# FUNCIÓN 1: CARGAR ETIQUETAS REALES
# ============================================================

def cargar_etiquetas():

    if not RUTA_ETIQUETAS.is_file():
        raise FileNotFoundError(
            f"No existe el CSV: {RUTA_ETIQUETAS}"
        )

    with RUTA_ETIQUETAS.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as archivo:

        lector = csv.DictReader(archivo)

        columnas = {
            "Archivo",
            "Puesto",
            "Momento",
            "Fotograma",
            "TiempoSegundos",
            "Etiqueta",
        }

        if not columnas.issubset(
            set(lector.fieldnames or [])
        ):
            raise ValueError(
                "El CSV no contiene las columnas esperadas."
            )

        registros = list(lector)

    if not registros:
        raise ValueError(
            "El dataset de evaluación está vacío."
        )

    nombres = [
        registro["Archivo"]
        for registro in registros
    ]

    if len(nombres) != len(set(nombres)):
        raise ValueError(
            "El CSV contiene imágenes duplicadas."
        )

    pendientes = [
        registro["Archivo"]
        for registro in registros
        if registro["Etiqueta"].strip() == ""
    ]

    invalidas = [
        registro["Archivo"]
        for registro in registros
        if registro["Etiqueta"].strip()
        not in ("", "0", "1")
    ]

    if invalidas:
        raise ValueError(
            "Existen etiquetas diferentes de 0 y 1: "
            + ", ".join(invalidas[:5])
        )

    if pendientes:
        raise ValueError(
            f"Existen {len(pendientes)} imágenes "
            "sin etiquetar. Completa el etiquetado "
            "antes de ejecutar esta evaluación."
        )

    return registros


# ============================================================
# FUNCIÓN 2: CALCULAR MÉTRICAS
# ============================================================

def calcular_metricas(reales, predicciones):
    """
    Clase positiva: OCUPADO (1).
    Clase negativa: LIBRE (0).

    Matriz:
                     Predicho
                    0       1
    Real 0         VN      FP
    Real 1         FN      VP
    """

    if len(reales) != len(predicciones):
        raise ValueError(
            "Las cantidades de etiquetas no coinciden."
        )

    if not reales:
        raise ValueError(
            "No existen datos para calcular métricas."
        )

    vn = sum(
        real == 0 and predicho == 0
        for real, predicho in zip(reales, predicciones)
    )

    fp = sum(
        real == 0 and predicho == 1
        for real, predicho in zip(reales, predicciones)
    )

    fn = sum(
        real == 1 and predicho == 0
        for real, predicho in zip(reales, predicciones)
    )

    vp = sum(
        real == 1 and predicho == 1
        for real, predicho in zip(reales, predicciones)
    )

    total = len(reales)

    accuracy = (vp + vn) / total

    precision = (
        vp / (vp + fp)
        if vp + fp > 0 else 0.0
    )

    recall = (
        vp / (vp + fn)
        if vp + fn > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    return {
        "Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1-score": round(f1 * 100, 2),
        "VerdaderosPositivos": vp,
        "VerdaderosNegativos": vn,
        "FalsosPositivos": fp,
        "FalsosNegativos": fn,
        "MatrizConfusion": [
            [vn, fp],
            [fn, vp],
        ],
    }


# ============================================================
# FUNCIÓN 3: EVALUAR VIDEO INDEPENDIENTE
# ============================================================

def evaluar_video_independiente():

    registros = cargar_etiquetas()

    modelo, checkpoint = cargar_modelo()

    reales = []
    predicciones = []
    detalle = []

    print(
        "\nSMARTPARKING AI - EVALUACIÓN INDEPENDIENTE"
    )
    print("-----------------------------------------")
    print("Video: demo1.mp4")
    print(f"Imágenes: {len(registros)}")
    print(
        f"Modelo entrenado: época "
        f"{checkpoint.get('epoca', 'N/D')}"
    )
    print("-----------------------------------------")

    for indice, registro in enumerate(
        registros, start=1
    ):

        nombre = registro["Archivo"]

        # Evitar que el CSV pueda referenciar
        # archivos fuera de la carpeta de imágenes.
        if Path(nombre).name != nombre:
            raise ValueError(
                f"Nombre de imagen inválido: {nombre}"
            )

        ruta_imagen = RUTA_IMAGENES / nombre

        if not ruta_imagen.is_file():
            raise FileNotFoundError(
                f"No existe la imagen: {ruta_imagen}"
            )

        etiqueta_real = int(
            registro["Etiqueta"].strip()
        )

        resultado = clasificar_imagen(
            modelo,
            ruta_imagen,
        )

        etiqueta_predicha = (
            1 if resultado["Estado"] == "OCUPADO"
            else 0
        )

        reales.append(etiqueta_real)
        predicciones.append(etiqueta_predicha)

        correcto = (
            etiqueta_real == etiqueta_predicha
        )

        detalle.append({
            "Archivo": nombre,
            "Puesto": registro["Puesto"],
            "Momento": registro["Momento"],
            "Fotograma": registro["Fotograma"],
            "TiempoSegundos": registro["TiempoSegundos"],
            "EtiquetaReal": etiqueta_real,
            "EtiquetaPredicha": etiqueta_predicha,
            "EstadoReal": (
                "OCUPADO" if etiqueta_real == 1
                else "LIBRE"
            ),
            "EstadoPredicho": resultado["Estado"],
            "ProbabilidadLibre": (
                resultado["ProbabilidadLibre"]
            ),
            "ProbabilidadOcupado": (
                resultado["ProbabilidadOcupado"]
            ),
            "Correcto": correcto,
        })

        estado = (
            "CORRECTO" if correcto
            else "ERROR"
        )

        print(
            f"[{indice:03d}/{len(registros):03d}] "
            f"{nombre} | "
            f"Real: {etiqueta_real} | "
            f"Predicho: {etiqueta_predicha} | "
            f"{estado}"
        )

    metricas = calcular_metricas(
        reales,
        predicciones,
    )

    errores = sum(
        not registro["Correcto"]
        for registro in detalle
    )

    resultado_final = {
        "FechaEvaluacion": (
            datetime.now().isoformat(
                timespec="seconds"
            )
        ),
        "TipoEvaluacion": "Video independiente",
        "VideoEntrenamiento": "demo.mp4",
        "VideoEvaluacion": "demo1.mp4",
        "Modelo": "CNN",
        "EpocaModelo": checkpoint.get("epoca"),
        "TotalImagenes": len(registros),
        "TotalPuestos": len({
            registro["Puesto"]
            for registro in registros
        }),
        "TotalCorrectas": len(registros) - errores,
        "TotalErrores": errores,
        "Metricas": metricas,
        "Predicciones": detalle,
    }

    RUTA_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True,
    )

    with RUTA_JSON.open(
        "w",
        encoding="utf-8",
    ) as archivo:

        json.dump(
            resultado_final,
            archivo,
            indent=4,
            ensure_ascii=False,
        )

    print("\n-----------------------------------------")
    print("RESULTADOS DE LA EVALUACIÓN")
    print("-----------------------------------------")

    print(
        f"Accuracy:  {metricas['Accuracy']:.2f}%"
    )
    print(
        f"Precision: {metricas['Precision']:.2f}%"
    )
    print(
        f"Recall:    {metricas['Recall']:.2f}%"
    )
    print(
        f"F1-score:  {metricas['F1-score']:.2f}%"
    )

    print(
        f"Aciertos: {len(registros) - errores}"
    )
    print(f"Errores: {errores}")

    print("\nMatriz de confusión:")
    print(
        "[[VN, FP],"
    )
    print(
        " [FN, VP]]"
    )
    print(metricas["MatrizConfusion"])

    print("-----------------------------------------")
    print(f"Resultados guardados: {RUTA_JSON}")

    return resultado_final


# ============================================================
# EJECUCIÓN DESDE TERMINAL
# ============================================================

if __name__ == "__main__":
    evaluar_video_independiente()
