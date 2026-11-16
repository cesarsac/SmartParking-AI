
"""
SMARTPARKING AI
Módulo: Procesamiento de video con CNN

Responsabilidades:
1. Cargar el modelo CNN entrenado.
2. Leer el video y los puestos configurados.
3. Clasificar los puestos mediante inferencia por lotes.
4. Aplicar estabilidad temporal a los cambios de estado.
5. Identificar estados iniciales y cambios confirmados.
6. Dibujar los resultados sobre cada fotograma.
7. Convertir automáticamente el video a H.264 con FFmpeg.
8. Registrar ejecuciones y cambios confirmados en SQL Server.
9. Devolver un resumen para la interfaz Streamlit.
No modifica el modelo entrenado ni las etiquetas.
"""

from pathlib import Path
import json
import shutil
import subprocess
import time

import cv2
import numpy as np

from ml_pipeline.cliente_api_analisis_cnn import (
    iniciar_ejecucion,
    finalizar_ejecucion,
    registrar_detecciones,
)

from ml_pipeline.estabilizar_video import (
    preparar_imagen, estimar_movimiento,
    matriz_resolucion_original, estabilizar_fotograma,
)
from ml_pipeline.inferir_puestos import (
    cargar_modelo,
    clasificar_puestos_lote,
)


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

RAIZ = Path(__file__).resolve().parents[1]

RUTA_VIDEO = (
    RAIZ / "datalake" / "videos" / "demo1.mp4"
)

RUTA_RESULTADOS = (
    RAIZ / "datalake" / "resultados"
)

RUTA_PUESTOS = RUTA_RESULTADOS / "puestos_demo1.json"

# Cambiar a False para comparar con el video sin estabilizar.
ESTABILIZACION_ACTIVA = True
# Reestimar la transformación aproximadamente cuatro veces por segundo.
INTERVALO_ESTABILIZACION_SEGUNDOS = 0.25

# Archivo intermedio generado por OpenCV.
RUTA_VIDEO_TEMPORAL = (
    RUTA_RESULTADOS / "video_cnn_temporal.mp4"
)

# Archivo final compatible con navegadores.
RUTA_SALIDA = (
    RUTA_RESULTADOS / "video_cnn_web.mp4"
)

# Frecuencia de ejecución de la CNN.
INTERVALO_SEGUNDOS = 1

# Análisis consecutivos necesarios para confirmar cambios.
ESTABILIDAD_ANALISIS = 2


# ============================================================
# CARGAR POLÍGONOS DEL VIDEO SELECCIONADO
# ============================================================

def cargar_configuracion_video():
    if not RUTA_PUESTOS.is_file():
        raise FileNotFoundError(f"No existe la configuración: {RUTA_PUESTOS}")
    with RUTA_PUESTOS.open("r", encoding="utf-8-sig") as archivo:
        configuracion = json.load(archivo)
    if configuracion.get("Video") != RUTA_VIDEO.name:
        raise ValueError(
            f"La configuración corresponde a {configuracion.get('Video')!r} "
            f"y el video seleccionado es {RUTA_VIDEO.name!r}."
        )
    puestos = configuracion.get("Puestos", [])
    if not puestos:
        raise ValueError("No hay puestos configurados.")

    codigos_registrados = set()
    for puesto in puestos:
        codigo = puesto.get("Codigo")
        if not isinstance(codigo, str) or not codigo.strip():
            raise ValueError("Código de puesto vacío o inválido.")
        if codigo in codigos_registrados:
            raise ValueError(f"Código de puesto duplicado: {codigo}")
        codigos_registrados.add(codigo)

        puntos = np.asarray(puesto.get("Coordenadas", []), dtype=float)
        if puntos.shape != (4, 2) or not np.isfinite(puntos).all():
            raise ValueError(f"Coordenadas inválidas: {puesto.get('Codigo')}")
    return configuracion


# ============================================================
# FUNCIÓN 1: ESTABILIDAD TEMPORAL
# ============================================================

def actualizar_estabilidad(resultados, estados, pendientes):
    """
    Actualiza los estados confirmados de los puestos.

    El primer análisis inicializa cada puesto.

    Los cambios posteriores se confirman cuando aparecen
    en ESTABILIDAD_ANALISIS análisis consecutivos.

    Retorna:
        Lista con los estados iniciales y los cambios
        confirmados durante este análisis.
    """

    cambios_confirmados = []

    for resultado in resultados:

        codigo = resultado["Puesto"]
        nuevo_estado = resultado["Estado"]

        # Primera observación del puesto.
        if codigo not in estados:

            estados[codigo] = resultado

            pendientes[codigo] = {
                "Estado": None,
                "Cantidad": 0
            }

            cambios_confirmados.append(resultado)

            continue

        # El estado coincide con el confirmado.
        if estados[codigo]["Estado"] == nuevo_estado:

            estados[codigo] = resultado

            pendientes[codigo] = {
                "Estado": None,
                "Cantidad": 0
            }

            continue

        # Existe un posible cambio de estado.
        pendiente = pendientes[codigo]

        if pendiente["Estado"] == nuevo_estado:
            pendiente["Cantidad"] += 1
        else:
            pendiente["Estado"] = nuevo_estado
            pendiente["Cantidad"] = 1

        # Confirmar cambio cuando alcanza la estabilidad.
        if pendiente["Cantidad"] >= ESTABILIDAD_ANALISIS:

            estados[codigo] = resultado

            pendientes[codigo] = {
                "Estado": None,
                "Cantidad": 0
            }

            cambios_confirmados.append(resultado)

    return cambios_confirmados


# ============================================================
# FUNCIÓN 2: CONTAR ESTADOS
# ============================================================

def contar_estados(estados):
    """
    Calcula la cantidad de puestos libres y ocupados
    a partir de los estados confirmados.
    """

    libres = sum(
        resultado["Estado"] == "LIBRE"
        for resultado in estados.values()
    )

    ocupados = sum(
        resultado["Estado"] == "OCUPADO"
        for resultado in estados.values()
    )

    return libres, ocupados


# ============================================================
# FUNCIÓN 3: DIBUJAR RESULTADOS
# ============================================================

def dibujar_resultados(
    fotograma,
    configuracion,
    estados,
    tiempo
):
    """
    Dibuja los polígonos y estados confirmados.

    Verde: LIBRE.
    Rojo: OCUPADO.

    También muestra los indicadores de ocupación
    y el tiempo del video.
    """

    for puesto in configuracion["Puestos"]:

        codigo = puesto["Codigo"]

        if codigo not in estados:
            continue

        resultado = estados[codigo]
        estado = resultado["Estado"]

        puntos = np.array(
            puesto["Coordenadas"],
            dtype=np.int32
        )

        color = (
            (0, 180, 0)
            if estado == "LIBRE"
            else (0, 0, 255)
        )

        # Dibujar contorno del puesto.
        cv2.polylines(
            fotograma,
            [puntos],
            True,
            color,
            5
        )

        x = int(puntos[:, 0].min())
        y = int(puntos[:, 1].min())

        # Dibujar código y estado.
        cv2.putText(
            fotograma,
            f"{codigo} {estado}",
            (x, max(30, y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA
        )

    libres, ocupados = contar_estados(estados)

    # Fondo del indicador superior.
    cv2.rectangle(
        fotograma,
        (20, 20),
        (760, 115),
        (25, 25, 25),
        -1
    )

    # Indicadores de ocupación.
    cv2.putText(
        fotograma,
        (
            f"SMARTPARKING AI | "
            f"LIBRES: {libres} | "
            f"OCUPADOS: {ocupados}"
        ),
        (40, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # Tiempo transcurrido dentro del video.
    cv2.putText(
        fotograma,
        f"Tiempo: {tiempo:.1f} s",
        (40, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        1,
        cv2.LINE_AA
    )

    return fotograma


# ============================================================
# FUNCIÓN 4: CONVERSIÓN AUTOMÁTICA A H.264
# ============================================================

def convertir_video_h264(ruta_origen, ruta_destino):
    """
    Convierte el MP4 generado por OpenCV a H.264.

    Utiliza FFmpeg instalado en Windows.

    Primero genera un archivo de conversión y,
    únicamente si termina correctamente,
    reemplaza el video final.

    Si falla, conserva el último video final válido.
    """

    ejecutable = shutil.which("ffmpeg")

    if ejecutable is None:
        raise RuntimeError(
            "FFmpeg no está disponible en el PATH. "
            "Verifica su instalación con ffmpeg -version."
        )

    ruta_conversion = ruta_destino.with_name(
        ruta_destino.stem + "_conversion.mp4"
    )

    comando = [
        ejecutable,
        "-y",
        "-i", str(ruta_origen),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(ruta_conversion)
    ]

    try:

        subprocess.run(
            comando,
            check=True,
            capture_output=True,
            text=True
        )

        if (
            not ruta_conversion.is_file()
            or ruta_conversion.stat().st_size == 0
        ):
            raise RuntimeError(
                "FFmpeg no generó un video válido."
            )

        # Reemplazar únicamente después de una
        # conversión exitosa.
        ruta_conversion.replace(ruta_destino)

        return str(ruta_destino)

    except subprocess.CalledProcessError as error:

        detalle = error.stderr or str(error)

        raise RuntimeError(
            "Error durante la conversión H.264:\n"
            + detalle[-1500:]
        ) from error

    finally:

        # Limpiar archivos parciales de conversión.
        ruta_conversion.unlink(missing_ok=True)


# ============================================================
# FUNCIÓN 5: PROCESAR VIDEO CON CNN
# ============================================================

def procesar_video(estabilizacion_activa: bool | None = None):
    """
    Procesa el video completo mediante CNN.

    Ejecuta la clasificación por lotes cada segundo,
    mantiene los estados confirmados, identifica cambios
    y genera un video compatible con navegadores.

    Retorna:
        Diccionario con el resumen del procesamiento.
    """

    if estabilizacion_activa is None:
        estabilizacion_activa = ESTABILIZACION_ACTIVA
    if not isinstance(estabilizacion_activa, bool):
        raise TypeError("estabilizacion_activa debe ser True o False.")

    # --------------------------------------------------------
    # VALIDACIONES INICIALES
    # --------------------------------------------------------

    if not RUTA_VIDEO.is_file():
        raise FileNotFoundError(
            f"No existe el video: {RUTA_VIDEO}"
        )

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg no está instalado o no está "
            "disponible en el PATH."
        )

    modelo, checkpoint = cargar_modelo()

    configuracion = cargar_configuracion_video()

    video = cv2.VideoCapture(str(RUTA_VIDEO))

    if not video.isOpened():
        video.release()
        raise RuntimeError(
            "No se pudo abrir el video."
        )

    escritor = None
    referencia_gris = None
    factor_referencia = None
    ultima_matriz = None
    estimaciones_validas = 0
    estimaciones_fallidas = 0

    estados = {}
    pendientes = {}

    fotogramas_procesados = 0
    analisis_realizados = 0

    # Indicadores de estados confirmados y persistencia SQL Server.
    estados_iniciales = 0
    cambios_detectados = 0
    detecciones_guardadas = 0

    inicio = time.perf_counter()

    try:
        ejecucion_id = iniciar_ejecucion(RUTA_VIDEO.name)
    except Exception:
        video.release()
        raise

    print(f"Ejecución SQL creada: {ejecucion_id}")

    try:
        # --------------------------------------------------------
        # PROCESAMIENTO DEL VIDEO
        # --------------------------------------------------------

        try:

            fps = float(
                video.get(cv2.CAP_PROP_FPS)
            )

            total = int(
                video.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            ancho = int(
                video.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            alto = int(
                video.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            if fps <= 0:
                raise ValueError("FPS inválidos.")

            if total <= 0:
                raise ValueError(
                    "El video no contiene fotogramas."
                )

            resolucion = configuracion["ResolucionOriginal"]

            if (ancho, alto) != (
                resolucion["Ancho"],
                resolucion["Alto"]
            ):
                raise ValueError(
                    "La resolución del video no coincide "
                    "con puestos_demo.json."
                )

            RUTA_RESULTADOS.mkdir(
                parents=True,
                exist_ok=True
            )

            # Eliminar el temporal de una ejecución anterior.
            RUTA_VIDEO_TEMPORAL.unlink(missing_ok=True)

            codec = cv2.VideoWriter_fourcc(*"mp4v")

            escritor = cv2.VideoWriter(
                str(RUTA_VIDEO_TEMPORAL),
                codec,
                fps,
                (ancho, alto)
            )

            if not escritor.isOpened():
                raise RuntimeError(
                    "No se pudo crear el video temporal."
                )

            salto_estabilizacion = max(
                1, round(fps * INTERVALO_ESTABILIZACION_SEGUNDOS)
            )

            salto = max(
                1,
                round(fps * INTERVALO_SEGUNDOS)
            )

            print(
                "\nSMARTPARKING AI - PROCESAMIENTO CNN"
            )
            print("-----------------------------------")
            print(f"Modelo: época {checkpoint['epoca']}")
            print(f"Puestos: {len(configuracion['Puestos'])}")
            print(f"Fotogramas: {total}")
            print(f"FPS: {fps:.2f}")
            print(f"Estabilización: {'ACTIVADA' if estabilizacion_activa else 'DESACTIVADA'}")
            print(
                f"Análisis cada: "
                f"{INTERVALO_SEGUNDOS} segundo(s)"
            )
            print(
                f"Estabilidad: "
                f"{ESTABILIDAD_ANALISIS} análisis"
            )

            # ----------------------------------------------------
            # RECORRER FOTOGRAMAS
            # ----------------------------------------------------

            for numero in range(total):

                correcto, fotograma = video.read()

                if not correcto:
                    raise RuntimeError(
                        "No se pudo leer el fotograma "
                        f"{numero}."
                    )

                # Referencia fija: primer fotograma del video.
                # La transformación se actualiza periódicamente y se
                # reutiliza entre actualizaciones para evitar ejecutar
                # ORB/RANSAC sobre cada fotograma 4K.
                if estabilizacion_activa:
                    if numero == 0:
                        referencia_gris, factor_referencia = preparar_imagen(
                            fotograma
                        )
                    elif numero % salto_estabilizacion == 0:
                        gris_actual, factor_actual = preparar_imagen(fotograma)
                        if abs(factor_actual - factor_referencia) > 1e-6:
                            raise ValueError("Cambió la escala de análisis.")
                        movimiento = estimar_movimiento(
                            referencia_gris, gris_actual
                        )
                        if movimiento is not None:
                            ultima_matriz = matriz_resolucion_original(
                                movimiento["matriz"], factor_referencia
                            )
                            estimaciones_validas += 1
                        else:
                            estimaciones_fallidas += 1
                            print(
                                f"Aviso: no se estimó movimiento en "
                                f"fotograma {numero}; se reutiliza "
                                "la última transformación válida."
                            )

                    if ultima_matriz is not None:
                        fotograma = estabilizar_fotograma(
                            fotograma, ultima_matriz
                        )

                # Ejecutar CNN solamente en los
                # fotogramas correspondientes.
                if numero % salto == 0:

                    resultados = clasificar_puestos_lote(
                        modelo,
                        fotograma,
                        configuracion["Puestos"]
                    )

                    # Ahora devuelve los cambios confirmados.
                    cambios = actualizar_estabilidad(
                        resultados,
                        estados,
                        pendientes
                    )

                    analisis_realizados += 1

                    libres, ocupados = contar_estados(
                        estados
                    )

                    # Identificar estados iniciales y cambios.
                    if analisis_realizados == 1:

                        estados_iniciales += len(cambios)

                        print(
                            f"Estados iniciales: "
                            f"{len(cambios)}"
                        )

                    else:

                        cambios_detectados += len(cambios)

                        for cambio in cambios:

                            print(
                                f"  CAMBIO CONFIRMADO | "
                                f"Puesto: {cambio['Puesto']} | "
                                f"Estado: {cambio['Estado']} | "
                                f"Fotograma: {numero}"
                            )

                    print(
                        f"Fotograma {numero:04d} | "
                        f"Tiempo {numero / fps:5.1f}s | "
                        f"Libres: {libres} | "
                        f"Ocupados: {ocupados}"
                    )

                    # Registrar estados iniciales y únicamente cambios
                    # confirmados. Cada llamada tiene transacción propia.
                    if cambios:
                        insertadas = registrar_detecciones(
                            resultados=cambios,
                            numero_fotograma=numero,
                            ejecucion_id=ejecucion_id,
                        )
                        detecciones_guardadas += insertadas
                        print(f"  Detecciones SQL insertadas: {insertadas}")

                # Dibujar sobre el fotograma.
                fotograma = dibujar_resultados(
                    fotograma,
                    configuracion,
                    estados,
                    numero / fps
                )

                # Guardar fotograma anotado.
                escritor.write(fotograma)

                fotogramas_procesados += 1

        finally:

            # Liberar recursos antes de utilizar FFmpeg.
            video.release()

            if escritor is not None:
                escritor.release()

        # --------------------------------------------------------
        # CONVERTIR VIDEO A H.264
        # --------------------------------------------------------

        print("-----------------------------------")
        print("Convirtiendo video a H.264...")

        convertir_video_h264(
            RUTA_VIDEO_TEMPORAL,
            RUTA_SALIDA
        )

        # Eliminar temporal después de conversión exitosa.
        RUTA_VIDEO_TEMPORAL.unlink(
            missing_ok=True
        )

        # --------------------------------------------------------
        # RESUMEN FINAL
        # --------------------------------------------------------

        duracion = time.perf_counter() - inicio

        libres, ocupados = contar_estados(estados)

        resumen = {
            "TotalPuestos": len(configuracion["Puestos"]),
            "Libres": libres,
            "Ocupados": ocupados,
            "FotogramasProcesados": fotogramas_procesados,
            "AnalisisRealizados": analisis_realizados,
            "TiempoProcesamiento": round(duracion, 1),
            "RutaVideo": str(RUTA_SALIDA),
            "EpocaModelo": checkpoint["epoca"],
            "EstadosIniciales": estados_iniciales,
            "CambiosConfirmados": cambios_detectados,
            "DeteccionesGuardadas": detecciones_guardadas,
            "EjecucionID": ejecucion_id,
            "EstabilizacionActiva": estabilizacion_activa,
            "EstimacionesValidas": estimaciones_validas,
            "EstimacionesFallidas": estimaciones_fallidas
        }

        print("-----------------------------------")
        print("Procesamiento finalizado correctamente.")
        print(
            f"Fotogramas procesados: "
            f"{fotogramas_procesados}"
        )
        print(
            f"Análisis CNN realizados: "
            f"{analisis_realizados}"
        )
        print(
            f"Estados iniciales: "
            f"{estados_iniciales}"
        )
        print(
            f"Cambios confirmados: "
            f"{cambios_detectados}"
        )
        print(
            f"Libres: {libres} | "
            f"Ocupados: {ocupados}"
        )
        print(
            f"Tiempo total: {duracion:.1f} segundos"
        )
        print(f"Video generado: {RUTA_SALIDA}")
        print(f"Ejecución SQL: {ejecucion_id}")
        print(f"Detecciones guardadas: {detecciones_guardadas}")
        if estabilizacion_activa:
            print(f"Transformaciones válidas: {estimaciones_validas}")
            print(f"Estimaciones fallidas: {estimaciones_fallidas}")

        finalizar_ejecucion(ejecucion_id, estado="FINALIZADO")
        return resumen

    except Exception:
        # La ejecución debe quedar marcada como fallida ante
        # errores de inferencia, escritura, SQL o conversión.
        try:
            finalizar_ejecucion(ejecucion_id, estado="FALLIDO")
        except Exception as error_cierre:
            print(f"No se pudo marcar la ejecución como FALLIDO: {error_cierre}")
        raise


# ============================================================
# EJECUCIÓN DESDE TERMINAL
# ============================================================

if __name__ == "__main__":
    procesar_video()
