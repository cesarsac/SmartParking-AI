
"""
SMARTPARKING AI
Módulo: Procesamiento de video

Responsabilidades:
1. Abrir archivos de video mediante OpenCV.
2. Consultar resolución, FPS y cantidad de fotogramas.
3. Calcular la duración aproximada del video.
4. Extraer y guardar un fotograma de prueba.

Este módulo no realiza predicciones de inteligencia artificial.
Su función es preparar los videos para su posterior análisis.
"""

from pathlib import Path
import cv2


# ============================================================
# CONFIGURACIÓN DE RUTAS
# ============================================================

# Directorio raíz del proyecto SmartParking-AI.
RUTA_PROYECTO = Path(__file__).resolve().parent.parent

# Carpeta donde almacenaremos los videos.
RUTA_VIDEOS = RUTA_PROYECTO / "datalake" / "videos"

# Carpeta donde almacenaremos los fotogramas extraídos.
RUTA_FOTOGRAMAS = RUTA_PROYECTO / "datalake" / "fotogramas"


# ============================================================
# FUNCIÓN 1: CONSULTAR INFORMACIÓN DEL VIDEO
# ============================================================

def consultar_informacion_video(ruta_video: str) -> dict:
    """
    Abre un video y consulta sus propiedades.

    Parámetros:
        ruta_video: Ruta del archivo MP4.

    Retorna:
        Diccionario con resolución, FPS, fotogramas
        y duración aproximada del video.
    """

    video = cv2.VideoCapture(str(ruta_video))

    if not video.isOpened():
        video.release()
        raise FileNotFoundError(
            f"No fue posible abrir el video: {ruta_video}"
        )

    try:
        ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(video.get(cv2.CAP_PROP_FPS))
        total_fotogramas = int(
            video.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        duracion = (
            total_fotogramas / fps
            if fps > 0 else 0
        )

        return {
            "archivo": Path(ruta_video).name,
            "ancho": ancho,
            "alto": alto,
            "fps": round(fps, 2),
            "total_fotogramas": total_fotogramas,
            "duracion_segundos": round(duracion, 2)
        }

    finally:
        # Liberar el archivo de video.
        video.release()


# ============================================================
# FUNCIÓN 2: EXTRAER UN FOTOGRAMA
# ============================================================

def extraer_fotograma(
    ruta_video: str,
    numero_fotograma: int = 0
) -> str:
    """
    Extrae un fotograma específico de un video.

    Parámetros:
        ruta_video: Ruta del video MP4.
        numero_fotograma: Posición del fotograma (desde 0).

    Retorna:
        Ruta del archivo JPG generado.
    """

    if numero_fotograma < 0:
        raise ValueError(
            "El número de fotograma no puede ser negativo."
        )

    video = cv2.VideoCapture(str(ruta_video))

    if not video.isOpened():
        video.release()
        raise FileNotFoundError(
            f"No fue posible abrir el video: {ruta_video}"
        )

    try:
        # Posicionar la lectura en el fotograma solicitado.
        video.set(
            cv2.CAP_PROP_POS_FRAMES,
            numero_fotograma
        )

        # Leer el fotograma.
        lectura_correcta, fotograma = video.read()

        if not lectura_correcta:
            raise ValueError(
                f"No se pudo leer el fotograma {numero_fotograma}."
            )

        # Crear carpeta de salida si no existe.
        RUTA_FOTOGRAMAS.mkdir(
            parents=True,
            exist_ok=True
        )

        # Nombre único por video y número de fotograma.
        nombre_video = Path(ruta_video).stem

        ruta_salida = (
            RUTA_FOTOGRAMAS /
            f"{nombre_video}_frame_{numero_fotograma:06d}.jpg"
        )

        # Guardar imagen JPG.
        guardado = cv2.imwrite(
            str(ruta_salida),
            fotograma
        )

        if not guardado:
            raise IOError(
                "No fue posible guardar el fotograma."
            )

        return str(ruta_salida)

    finally:
        # Cerrar el video aunque ocurra un error.
        video.release()


# ============================================================
# EJECUCIÓN DE PRUEBA
# ============================================================

if __name__ == "__main__":

    ruta_video = RUTA_VIDEOS / "demo.mp4"

    print("\nSMARTPARKING AI - PROCESAMIENTO DE VIDEO")
    print("--------------------------------------")

    if not ruta_video.is_file():
        print(f"Video no encontrado: {ruta_video}")
        print("Coloca un archivo demo.mp4 en datalake/videos.")

    else:
        informacion = consultar_informacion_video(
            str(ruta_video)
        )

        print("\nINFORMACIÓN DEL VIDEO:")

        for campo, valor in informacion.items():
            print(f"{campo}: {valor}")

        ruta_imagen = extraer_fotograma(
            str(ruta_video),
            numero_fotograma=0
        )

        print(f"\nFotograma guardado en: {ruta_imagen}")
