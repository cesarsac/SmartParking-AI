"""SmartParking AI - Interfaz Streamlit para análisis CNN con estabilización opcional."""
from pathlib import Path
import streamlit as st

from ml_pipeline.procesamiento_video import consultar_informacion_video
from ml_pipeline.procesar_video_cnn import (
    procesar_video,
    cargar_configuracion_video,
    RUTA_VIDEO,
    RUTA_SALIDA,
    INTERVALO_SEGUNDOS,
    ESTABILIDAD_ANALISIS,
    ESTABILIZACION_ACTIVA,
    INTERVALO_ESTABILIZACION_SEGUNDOS,
)

st.title("🚗 SmartParking AI")
st.subheader("Análisis de video mediante CNN")
st.caption(
    "Detecta los puestos libres y ocupados mediante la CNN entrenada. "
    "Puedes compensar movimientos ligeros de la cámara."
)

# Validar el video y sus polígonos asociados.
if not RUTA_VIDEO.is_file():
    st.error(f"No se encontró el video: {RUTA_VIDEO}")
    st.stop()

try:
    configuracion = cargar_configuracion_video()
    informacion = consultar_informacion_video(str(RUTA_VIDEO))
except Exception as error:
    st.error(f"No se pudo cargar la configuración: {error}")
    st.stop()

st.markdown("### Información del video")
st.caption(f"Video seleccionado: {RUTA_VIDEO.name}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Puestos configurados", len(configuracion["Puestos"]))
c2.metric("Fotogramas", informacion["total_fotogramas"])
c3.metric("FPS", informacion["fps"])
c4.metric("Duración", f'{informacion["duracion_segundos"]:.1f} s')
st.divider()

st.markdown("### Configuración del análisis")
c1, c2 = st.columns(2)
with c1:
    st.info(f"Frecuencia CNN: cada {INTERVALO_SEGUNDOS} segundo(s)")
with c2:
    st.info(f"Estabilidad temporal: {ESTABILIDAD_ANALISIS} análisis consecutivos")

estabilizacion = st.toggle(
    "Activar estabilización de cámara",
    value=ESTABILIZACION_ACTIVA,
    help="Compensa movimientos de cámara mediante ORB y RANSAC antes de clasificar los puestos.",
)
if estabilizacion:
    st.caption(
        "Estabilización activada: actualización de la transformación "
        f"aproximadamente cada {INTERVALO_ESTABILIZACION_SEGUNDOS} segundos."
    )
else:
    st.caption("Estabilización desactivada: se analizarán los fotogramas originales.")

st.markdown("### Procesar video")
if st.button("▶️ Iniciar análisis con CNN", type="primary", use_container_width=True):
    # Evitar mostrar el resumen de una ejecución anterior si ocurre un error.
    st.session_state.pop("resumen_cnn", None)
    try:
        with st.spinner("Analizando los puestos y convirtiendo el video a H.264..."):
            resumen = procesar_video(estabilizacion_activa=estabilizacion)
        st.session_state["resumen_cnn"] = resumen
        st.success("Procesamiento finalizado correctamente.")
    except Exception as error:
        st.error(f"Error durante el procesamiento: {error}")

if "resumen_cnn" in st.session_state:
    resumen = st.session_state["resumen_cnn"]
    st.markdown("### Resultados de ocupación")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total de puestos", resumen["TotalPuestos"])
    c2.metric("Libres", resumen["Libres"])
    c3.metric("Ocupados", resumen["Ocupados"])
    c4.metric("Tiempo total", f'{resumen["TiempoProcesamiento"]:.1f} s')
    st.caption(
        f'Fotogramas procesados: {resumen["FotogramasProcesados"]} | '
        f'Análisis CNN: {resumen["AnalisisRealizados"]} | '
        f'Modelo: época {resumen["EpocaModelo"]}'
    )
    st.markdown("#### Estabilización y registros")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estabilización", "Activada" if resumen.get("EstabilizacionActiva") else "Desactivada")
    c2.metric("Transformaciones válidas", resumen.get("EstimacionesValidas", 0))
    c3.metric("Estimaciones fallidas", resumen.get("EstimacionesFallidas", 0))
    c4.metric("Cambios confirmados", resumen.get("CambiosConfirmados", 0))
    st.caption(
        f'Ejecución SQL: {resumen.get("EjecucionID", "—")} | '
        f'Detecciones guardadas: {resumen.get("DeteccionesGuardadas", 0)}'
    )

st.divider()
st.markdown("### Resultado del análisis")
if RUTA_SALIDA.is_file():
    # Streamlit puede almacenar el video en caché: usar los bytes del archivo actualizado.
    video_bytes = RUTA_SALIDA.read_bytes()
    st.video(video_bytes, format="video/mp4")
    st.caption(f"Video procesado: {RUTA_SALIDA.name}")
    st.download_button(
        "⬇️ Descargar video procesado",
        data=video_bytes,
        file_name=RUTA_SALIDA.name,
        mime="video/mp4",
        use_container_width=True,
    )
else:
    st.info("Todavía no existe un video procesado.")
