
"""
SmartParking AI
Interfaz Streamlit para análisis de video con CNN.

Funcionalidades:
- Consultar información del video.
- Ejecutar procesamiento con la CNN entrenada.
- Reproducir el video procesado.
"""

from pathlib import Path

import streamlit as st

from ml_pipeline.procesamiento_video import (
    consultar_informacion_video
)

from ml_pipeline.procesar_video_cnn import (
    procesar_video,
    RUTA_VIDEO,
    RUTA_SALIDA,
    INTERVALO_SEGUNDOS,
    ESTABILIDAD_ANALISIS
)

from ml_pipeline.generar_dataset import cargar_puestos

RAIZ = Path(__file__).resolve().parents[1]

RUTA_VIDEO_WEB = (
    RAIZ / "datalake" / "resultados" / "video_cnn_web.mp4"
)

# ============================================================
# CABECERA
# ============================================================

st.title("🚗 SmartParking AI")
st.subheader("Análisis de video mediante CNN")

st.caption(
    "Detecta automáticamente los puestos libres y ocupados "
    "utilizando el modelo de inteligencia artificial entrenado."
)


# ============================================================
# VALIDACIÓN DE ARCHIVOS
# ============================================================

if not RUTA_VIDEO.is_file():
    st.error(f"No se encontró el video: {RUTA_VIDEO}")
    st.stop()

try:
    configuracion = cargar_puestos()
    informacion = consultar_informacion_video(str(RUTA_VIDEO))
except Exception as error:
    st.error(f"No se pudo cargar la configuración: {error}")
    st.stop()


# ============================================================
# INDICADORES DEL VIDEO
# ============================================================

st.markdown("### Información del video")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Puestos configurados", len(configuracion["Puestos"]))
col2.metric("Fotogramas", informacion["total_fotogramas"])
col3.metric("FPS", informacion["fps"])
col4.metric(
    "Duración",
    f'{informacion["duracion_segundos"]:.1f} s'
)

st.divider()


# ============================================================
# CONFIGURACIÓN DE PROCESAMIENTO
# ============================================================

st.markdown("### Configuración del análisis")

col_frecuencia, col_estabilidad = st.columns(2)

with col_frecuencia:
    st.info(
        f"Frecuencia: 1 análisis cada "
        f"{INTERVALO_SEGUNDOS} segundo(s)"
    )

with col_estabilidad:
    st.info(
        f"Estabilidad temporal: "
        f"{ESTABILIDAD_ANALISIS} análisis consecutivos"
    )



# ============================================================
# EJECUCIÓN DE LA CNN
# ============================================================

st.markdown("### Procesar video")

if st.button(
    "▶️ Iniciar análisis con CNN",
    type="primary",
    use_container_width=True
):

    try:
        with st.spinner(
            "Analizando los puestos y convirtiendo "
            "el video a H.264..."
        ):
            resumen = procesar_video()

        # Conservar los resultados durante la sesión.
        st.session_state["resumen_cnn"] = resumen

        st.success(
            "Procesamiento finalizado correctamente."
        )

    except Exception as error:
        st.error(
            f"Error durante el procesamiento: {error}"
        )


# ============================================================
# INDICADORES DEL RESULTADO
# ============================================================

if "resumen_cnn" in st.session_state:

    resumen = st.session_state["resumen_cnn"]

    st.markdown("### Resultados de ocupación")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total de puestos",
        resumen["TotalPuestos"]
    )

    col2.metric(
        "Libres",
        resumen["Libres"]
    )

    col3.metric(
        "Ocupados",
        resumen["Ocupados"]
    )

    col4.metric(
        "Tiempo total",
        f'{resumen["TiempoProcesamiento"]:.1f} s'
    )

    st.caption(
        f'Fotogramas procesados: '
        f'{resumen["FotogramasProcesados"]} | '
        f'Análisis CNN: '
        f'{resumen["AnalisisRealizados"]} | '
        f'Modelo: época '
        f'{resumen["EpocaModelo"]}'
    )





# ============================================================
# REPRODUCCIÓN DEL VIDEO GENERADO
# ============================================================

st.divider()
st.markdown("### Resultado del análisis")

if RUTA_SALIDA.is_file():

    st.video(
        str(RUTA_SALIDA),
        format="video/mp4"
    )

    st.caption(
        f"Video procesado: {RUTA_SALIDA.name}"
    )

    st.download_button(
        label="⬇️ Descargar video procesado",
        data=RUTA_SALIDA.read_bytes(),
        file_name=RUTA_SALIDA.name,
        mime="video/mp4",
        use_container_width=True
    )

else:
    st.info(
        "Todavía no existe un video procesado."
    )
