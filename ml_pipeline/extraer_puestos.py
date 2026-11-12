
"""
SMARTPARKING AI
Módulo: Extracción de imágenes de puestos

Responsabilidades:
1. Leer los polígonos configurados en JSON.
2. Localizar cada puesto dentro del fotograma.
3. Recortar la región correspondiente.
4. Guardar las imágenes individuales.

Esta etapa no clasifica los puestos como libres u ocupados.
"""

import json
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURACIÓN DE RUTAS
# ============================================================

RAIZ = Path(__file__).resolve().parent.parent

RUTA_IMAGEN = (
    RAIZ / "datalake" / "fotogramas"
    / "demo_frame_000000.jpg"
)

RUTA_JSON = (
    RAIZ / "datalake" / "resultados"
    / "puestos_demo.json"
)

RUTA_SALIDA = (
    RAIZ / "datalake" / "fotogramas"
    / "puestos"
)


# ============================================================
# FUNCIÓN: EXTRAER LOS PUESTOS CONFIGURADOS
# ============================================================

def extraer_imagenes_puestos():
    """
    Extrae una imagen por cada puesto configurado.

    Utiliza el rectángulo delimitador del polígono
    para obtener el recorte de cada puesto.

    Retorna:
        Lista de rutas de las imágenes generadas.
    """

    # Verificar archivos de entrada.
    if not RUTA_IMAGEN.is_file():
        raise FileNotFoundError(
            f"No existe el fotograma: {RUTA_IMAGEN}"
        )

    if not RUTA_JSON.is_file():
        raise FileNotFoundError(
            f"No existe la configuración: {RUTA_JSON}"
        )

    # Leer fotograma original.
    imagen = cv2.imread(str(RUTA_IMAGEN))

    if imagen is None:
        raise RuntimeError(
            "No fue posible leer el fotograma."
        )

    alto, ancho = imagen.shape[:2]

    # Leer coordenadas de los puestos.
    with open(RUTA_JSON, "r", encoding="utf-8") as archivo:
        configuracion = json.load(archivo)

    RUTA_SALIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    imagenes_generadas = []

    for puesto in configuracion["Puestos"]:

        codigo = puesto["Codigo"]

        puntos = np.array(
            puesto["Coordenadas"],
            dtype=np.int32
        )

        # Obtener el rectángulo que contiene el polígono.
        x, y, w, h = cv2.boundingRect(puntos)

        # Respetar los límites del fotograma.
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(ancho, x + w)
        y2 = min(alto, y + h)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Coordenadas inválidas para {codigo}."
            )

        # Recortar la imagen del puesto.
        recorte = imagen[y1:y2, x1:x2]

        ruta_salida = RUTA_SALIDA / f"{codigo}.jpg"

        guardado = cv2.imwrite(
            str(ruta_salida),
            recorte
        )

        if not guardado:
            raise IOError(
                f"No fue posible guardar {codigo}."
            )

        imagenes_generadas.append(str(ruta_salida))

        print(
            f"{codigo}: imagen generada "
            f"({recorte.shape[1]}x{recorte.shape[0]})"
        )

    return imagenes_generadas


# ============================================================
# EJECUCIÓN DE PRUEBA
# ============================================================

if __name__ == "__main__":

    print("\nSMARTPARKING AI - EXTRACCIÓN DE PUESTOS")
    print("--------------------------------------")

    rutas = extraer_imagenes_puestos()

    print(
        f"\nTotal de imágenes generadas: {len(rutas)}"
    )

    print(f"Carpeta de salida: {RUTA_SALIDA}")
