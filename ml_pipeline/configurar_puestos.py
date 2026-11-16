
"""
SMARTPARKING AI
Módulo: Configuración visual de puestos

Funciones:
1. Mostrar el primer fotograma del parqueadero.
2. Permitir seleccionar cuatro puntos por puesto.
3. Dibujar los polígonos de los puestos configurados.
4. Convertir coordenadas visuales a resolución original.
5. Guardar la configuración en un archivo JSON.

Controles:
- Clic izquierdo: seleccionar un punto.
- Z: deshacer el último punto.
- G: guardar el puesto actual (4 puntos).
- R: reiniciar los puntos del puesto actual.
- Q o ESC: salir y guardar los puestos completados.
"""

import argparse
import json
import os
from pathlib import Path

import cv2


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_VIDEOS = RUTA_PROYECTO / "datalake" / "videos"
RUTA_RESULTADOS = RUTA_PROYECTO / "datalake" / "resultados"

# Número máximo total de puestos por video.
MAX_PUESTOS = 21

# Tamaño máximo de la ventana de visualización.
ANCHO_MAXIMO = 1280
ALTO_MAXIMO = 800

NOMBRE_VENTANA = "SmartParking AI - Configurar puestos"

NOMBRE_VIDEO = None
RUTA_VIDEO = None
RUTA_CONFIGURACION = None


def seleccionar_video():
    """Selecciona un MP4 y determina su JSON independiente."""
    global NOMBRE_VIDEO, RUTA_VIDEO, RUTA_CONFIGURACION

    parser = argparse.ArgumentParser(
        description="Configurar puestos de SmartParking AI"
    )
    parser.add_argument(
        "--video",
        default="demo.mp4",
        help="Nombre del MP4 ubicado en datalake/videos"
    )
    argumentos = parser.parse_args()

    NOMBRE_VIDEO = Path(argumentos.video).name
    if NOMBRE_VIDEO != argumentos.video:
        raise ValueError("Indica únicamente el nombre del archivo MP4.")
    if Path(NOMBRE_VIDEO).suffix.lower() != ".mp4":
        raise ValueError("El archivo seleccionado debe ser MP4.")

    RUTA_VIDEO = RUTA_VIDEOS / NOMBRE_VIDEO
    if not RUTA_VIDEO.is_file():
        raise FileNotFoundError(f"No se encontró el video: {RUTA_VIDEO}")

    RUTA_CONFIGURACION = (
        RUTA_RESULTADOS / f"puestos_{Path(NOMBRE_VIDEO).stem}.json"
    )
    print(f"Video seleccionado: {NOMBRE_VIDEO}")
    print(f"Configuración de puestos: {RUTA_CONFIGURACION}")


def obtener_primer_fotograma():
    """Obtiene el primer fotograma directamente, sin guardar un JPG."""
    video = cv2.VideoCapture(str(RUTA_VIDEO))
    try:
        if not video.isOpened():
            raise RuntimeError(f"No se pudo abrir el video: {RUTA_VIDEO}")
        correcto, fotograma = video.read()
        if not correcto or fotograma is None:
            raise RuntimeError("No se pudo leer el primer fotograma.")
        return fotograma
    finally:
        video.release()


# ============================================================
# ESTADO DE LA CONFIGURACIÓN
# ============================================================

puntos_actuales = []
puestos_configurados = []

imagen_original = None
imagen_visualizacion = None

factor_x = 1.0
factor_y = 1.0


# ============================================================
# CARGAR CONFIGURACIÓN PREVIA SIN PERDER PUESTOS
# ============================================================

def cargar_configuracion_previa():
    if not RUTA_CONFIGURACION.exists():
        print("No existe configuración previa. Se comenzará desde P001.")
        return

    with RUTA_CONFIGURACION.open("r", encoding="utf-8") as archivo:
        datos = json.load(archivo)

    resolucion = datos.get("ResolucionOriginal", {})
    if (resolucion.get("Ancho") != imagen_original.shape[1]
            or resolucion.get("Alto") != imagen_original.shape[0]):
        raise RuntimeError("La resolución del JSON no coincide con el fotograma. No se modificó el archivo.")
    if datos.get("Video") != NOMBRE_VIDEO:
        raise RuntimeError("El JSON corresponde a otro video. No se modificó el archivo.")

    existentes = datos.get("Puestos")
    if not isinstance(existentes, list) or len(existentes) > MAX_PUESTOS:
        raise RuntimeError("Lista de puestos inválida o superior al límite; no se modificó el archivo.")

    codigos = set()
    for indice, puesto in enumerate(existentes, start=1):
        esperado = f"P{indice:03d}"
        if not isinstance(puesto, dict) or puesto.get("Codigo") != esperado:
            raise RuntimeError(f"Se esperaba {esperado} en la posición {indice}. No se modificó el JSON.")
        puntos = puesto.get("Coordenadas")
        if (not isinstance(puntos, list) or len(puntos) != 4
                or any(not isinstance(pt, list) or len(pt) != 2
                       or not all(isinstance(n, (int, float)) for n in pt)
                       for pt in puntos)):
            raise RuntimeError(f"Coordenadas inválidas en {esperado}.")
        if esperado in codigos:
            raise RuntimeError(f"Código duplicado: {esperado}.")
        codigos.add(esperado)

    puestos_configurados.extend(existentes)
    print(f"Se recuperaron {len(existentes)} puestos existentes.")
    print(f"El siguiente puesto será P{len(existentes) + 1:03d}.")


# ============================================================
# FUNCIÓN 1: CONVERTIR COORDENADAS
# ============================================================

def convertir_coordenadas(x, y):
    """
    Convierte coordenadas de la imagen reducida
    a coordenadas de la imagen original.
    """

    x_original = round(x * factor_x)
    y_original = round(y * factor_y)

    x_original = max(
        0, min(x_original, imagen_original.shape[1] - 1)
    )

    y_original = max(
        0, min(y_original, imagen_original.shape[0] - 1)
    )

    return [x_original, y_original]


# ============================================================
# FUNCIÓN 2: CAPTURAR CLICS DEL MOUSE
# ============================================================

def seleccionar_punto(evento, x, y, flags, parametros):
    """
    Captura los puntos seleccionados con el mouse.

    Cada puesto debe tener exactamente cuatro puntos.
    """

    if evento != cv2.EVENT_LBUTTONDOWN:
        return

    if len(puestos_configurados) >= MAX_PUESTOS:
        return

    if len(puntos_actuales) >= 4:
        return

    punto = convertir_coordenadas(x, y)

    puntos_actuales.append(punto)

    print(
        f"Punto {len(puntos_actuales)}/4 "
        f"seleccionado: {punto}"
    )


# ============================================================
# FUNCIÓN 3: DIBUJAR PUESTOS Y PUNTOS
# ============================================================

def dibujar_configuracion():
    """
    Dibuja los puestos guardados y los puntos
    del puesto que se está configurando.
    """

    imagen = imagen_visualizacion.copy()

    # Dibujar puestos ya configurados.
    for puesto in puestos_configurados:

        puntos = puesto["Coordenadas"]

        puntos_visualizacion = [
            (
                round(p[0] / factor_x),
                round(p[1] / factor_y)
            )
            for p in puntos
        ]

        import numpy as np

        poligono = np.array(
            puntos_visualizacion,
            dtype=np.int32
        )

        cv2.polylines(
            imagen,
            [poligono],
            True,
            (0, 255, 0),
            2
        )

        x, y = puntos_visualizacion[0]

        cv2.putText(
            imagen,
            puesto["Codigo"],
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    # Dibujar puntos del puesto actual.
    puntos_pantalla = []

    for punto in puntos_actuales:

        x = round(punto[0] / factor_x)
        y = round(punto[1] / factor_y)

        puntos_pantalla.append((x, y))

        cv2.circle(
            imagen,
            (x, y),
            5,
            (0, 255, 255),
            -1
        )

    # Unir los puntos seleccionados.
    for indice in range(1, len(puntos_pantalla)):
        cv2.line(
            imagen,
            puntos_pantalla[indice - 1],
            puntos_pantalla[indice],
            (0, 255, 255),
            2
        )

    # Cerrar visualmente el polígono cuando hay 4 puntos.
    if len(puntos_pantalla) == 4:
        cv2.line(
            imagen,
            puntos_pantalla[-1],
            puntos_pantalla[0],
            (0, 255, 255),
            2
        )

    # Mostrar instrucciones sobre la imagen.
    texto = (
        f"Puestos: {len(puestos_configurados)}/{MAX_PUESTOS}"
        f" | Puntos: {len(puntos_actuales)}/4"
        f" | G: Guardar | Z: Deshacer | R: Reiniciar | Q: Salir"
    )

    cv2.rectangle(
        imagen,
        (0, 0),
        (imagen.shape[1], 38),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        imagen,
        texto,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return imagen


# ============================================================
# FUNCIÓN 4: GUARDAR CONFIGURACIÓN JSON
# ============================================================

def guardar_configuracion():
    """
    Guarda los puestos configurados en un archivo JSON.
    Las coordenadas corresponden a la resolución original.
    """

    RUTA_CONFIGURACION.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    datos = {
        "Video": NOMBRE_VIDEO,
        "ResolucionOriginal": {
            "Ancho": imagen_original.shape[1],
            "Alto": imagen_original.shape[0]
        },
        "TotalPuestos": len(puestos_configurados),
        "Puestos": puestos_configurados
    }

    # Escritura atómica: evita dejar un JSON incompleto si ocurre un fallo.
    ruta_temporal = RUTA_CONFIGURACION.with_suffix(".json.tmp")
    with ruta_temporal.open("w", encoding="utf-8") as archivo:
        json.dump(datos, archivo, indent=4, ensure_ascii=False)
    os.replace(ruta_temporal, RUTA_CONFIGURACION)

    print(
        f"\nConfiguración guardada en: "
        f"{RUTA_CONFIGURACION}"
    )


# ============================================================
# FUNCIÓN 5: EJECUTAR CONFIGURADOR
# ============================================================

def ejecutar_configurador():
    """
    Inicializa la imagen y permite configurar
    hasta veintiún puestos de parqueadero.
    """

    global imagen_original
    global imagen_visualizacion
    global factor_x
    global factor_y

    # Limpiar estado por si el configurador se ejecuta más de una vez.
    puntos_actuales.clear()
    puestos_configurados.clear()

    seleccionar_video()
    imagen_original = obtener_primer_fotograma()

    alto_original, ancho_original = imagen_original.shape[:2]

    escala = min(
        ANCHO_MAXIMO / ancho_original,
        ALTO_MAXIMO / alto_original,
        1.0
    )

    ancho_visual = round(ancho_original * escala)
    alto_visual = round(alto_original * escala)

    imagen_visualizacion = cv2.resize(
        imagen_original,
        (ancho_visual, alto_visual),
        interpolation=cv2.INTER_AREA
    )

    factor_x = ancho_original / ancho_visual
    factor_y = alto_original / alto_visual

    print("\nSMARTPARKING AI - CONFIGURADOR DE PUESTOS")
    print("----------------------------------------")
    print(f"Resolución original: {ancho_original}x{alto_original}")
    print(f"Resolución visual: {ancho_visual}x{alto_visual}")
    cargar_configuracion_previa()
    if len(puestos_configurados) >= MAX_PUESTOS:
        print("Ya están configurados los 21 puestos. No hay cambios que guardar.")
        return
    print("Selecciona 4 puntos alrededor de cada puesto NUEVO.")

    cv2.namedWindow(
        NOMBRE_VENTANA,
        cv2.WINDOW_AUTOSIZE
    )

    cv2.setMouseCallback(
        NOMBRE_VENTANA,
        seleccionar_punto
    )

    while True:

        imagen = dibujar_configuracion()

        cv2.imshow(
            NOMBRE_VENTANA,
            imagen
        )

        tecla = cv2.waitKey(30) & 0xFF

        # G: guardar el puesto actual.
        if tecla == ord("g"):

            if len(puntos_actuales) != 4:
                print(
                    "Debes seleccionar exactamente 4 puntos."
                )
                continue

            codigo = (
                f"P{len(puestos_configurados) + 1:03d}"
            )

            puestos_configurados.append({
                "Codigo": codigo,
                "Coordenadas": [
                    punto.copy()
                    for punto in puntos_actuales
                ]
            })

            puntos_actuales.clear()

            guardar_configuracion()

            print(f"Puesto {codigo} guardado correctamente.")

        # Z: deshacer el último punto.
        elif tecla == ord("z"):

            if puntos_actuales:
                puntos_actuales.pop()

        # R: reiniciar selección actual.
        elif tecla == ord("r"):

            puntos_actuales.clear()

        # Q o ESC: salir.
        elif tecla in (ord("q"), 27):
            break

        if len(puestos_configurados) >= MAX_PUESTOS:
            print(f"\nSe configuraron los {MAX_PUESTOS} puestos.")
            break

    cv2.destroyAllWindows()


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    ejecutar_configurador()
