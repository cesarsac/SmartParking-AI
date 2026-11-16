
"""
SMARTPARKING AI
Módulo: Visualización de modelos de inteligencia artificial.

Responsabilidades:
1. Consultar los modelos registrados mediante FastAPI.
2. Mostrar las características del modelo seleccionado.
3. Consultar las métricas de evaluación.
4. Visualizar la matriz de confusión.
5. Mostrar el historial de evaluaciones.

Este módulo no modifica SQL Server.
"""

import os

import pandas as pd
import requests
import streamlit as st


# ============================================================
# CONFIGURACIÓN DE LA API
# ============================================================

URL_API = os.getenv(
    "SMARTPARKING_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

TIMEOUT = 12


# ============================================================
# CONSULTAS A FASTAPI
# ============================================================

def consultar_modelos():
    """Obtiene los modelos registrados en SQL Server."""

    respuesta = requests.get(
        f"{URL_API}/api/modelos/",
        timeout=TIMEOUT
    )
    respuesta.raise_for_status()

    datos = respuesta.json()

    if not isinstance(datos, dict) or not isinstance(
        datos.get("modelos"), list
    ):
        raise ValueError(
            "La API no devolvió una lista válida de modelos."
        )

    return datos["modelos"]


def consultar_evaluaciones(modelo_id):
    """Obtiene las evaluaciones registradas de un modelo."""

    respuesta = requests.get(
        f"{URL_API}/api/modelos/{modelo_id}/evaluaciones",
        params={"limite": 100},
        timeout=TIMEOUT
    )
    respuesta.raise_for_status()

    datos = respuesta.json()

    if not isinstance(datos, dict) or not isinstance(
        datos.get("evaluaciones"), list
    ):
        raise ValueError(
            "La API no devolvió una lista válida de evaluaciones."
        )

    return datos["evaluaciones"]


# ============================================================
# FUNCIONES DE PRESENTACIÓN
# ============================================================

def porcentaje(valor):
    """Convierte una métrica decimal a porcentaje."""
    if valor is None:
        return "N/D"
    return f"{float(valor) * 100:.2f}%"


def mostrar_informacion_modelo(modelo):
    """Presenta las características registradas del modelo."""

    st.subheader("Información del modelo")

    columna1, columna2, columna3 = st.columns(3)

    columna1.metric(
        "Modelo ID",
        modelo.get("ModeloID", "N/D")
    )

    columna2.metric(
        "Versión",
        modelo.get("Version", "N/D")
    )

    columna3.metric(
        "Estado",
        "ACTIVO" if modelo.get("Activo") else "INACTIVO"
    )

    st.markdown(f"**Nombre:** {modelo.get('Nombre', 'N/D')}")
    st.markdown(
        f"**Arquitectura:** {modelo.get('Arquitectura') or 'N/D'}"
    )
    st.markdown(
        f"**Ruta del modelo:** `{modelo.get('RutaModelo') or 'N/D'}`"
    )
    st.markdown(
        "**Fecha de entrenamiento:** "
        f"{modelo.get('FechaEntrenamiento') or 'N/D'}"
    )


def mostrar_metricas(evaluacion):
    """Presenta los indicadores de una evaluación."""

    st.subheader("Métricas de evaluación")

    indicadores = st.columns(4)

    indicadores[0].metric(
        "Accuracy",
        porcentaje(evaluacion.get("Accuracy"))
    )
    indicadores[1].metric(
        "Precision",
        porcentaje(evaluacion.get("Precision"))
    )
    indicadores[2].metric(
        "Recall",
        porcentaje(evaluacion.get("Recall"))
    )
    indicadores[3].metric(
        "F1-Score",
        porcentaje(evaluacion.get("F1Score"))
    )

    columna1, columna2, columna3 = st.columns(3)

    columna1.metric(
        "Muestras evaluadas",
        evaluacion.get("TotalMuestras", 0)
    )

    loss = evaluacion.get("LossValidacion")
    columna2.metric(
        "Loss de validación",
        f"{float(loss):.6f}" if loss is not None else "N/D"
    )

    columna3.metric(
        "Tipo de evaluación",
        evaluacion.get("TipoEvaluacion", "N/D")
    )

    if evaluacion.get("TipoEvaluacion") == "VALIDACION":
        st.info(
            "Estas métricas corresponden a validación interna. "
            "No representan todavía el rendimiento en un video "
            "completamente independiente."
        )


def mostrar_matriz_confusion(evaluacion):
    """Visualiza la matriz de confusión de dos clases."""

    st.subheader("Matriz de confusión")

    matriz = evaluacion.get("MatrizConfusion")

    if (
        not isinstance(matriz, list)
        or len(matriz) != 2
        or any(
            not isinstance(fila, list) or len(fila) != 2
            for fila in matriz
        )
    ):
        st.info(
            "Esta evaluación no tiene una matriz de confusión válida."
        )
        return

    tabla = pd.DataFrame(
        matriz,
        index=["Real: LIBRE", "Real: OCUPADO"],
        columns=["Predicho: LIBRE", "Predicho: OCUPADO"]
    )

    st.dataframe(
        tabla,
        width="stretch"
    )

    verdaderos_negativos = matriz[0][0]
    falsos_positivos = matriz[0][1]
    falsos_negativos = matriz[1][0]
    verdaderos_positivos = matriz[1][1]

    st.caption(
        f"Correctos: {verdaderos_negativos + verdaderos_positivos} | "
        f"Falsos positivos: {falsos_positivos} | "
        f"Falsos negativos: {falsos_negativos}"
    )


def mostrar_historial(evaluaciones):
    """Presenta el historial de evaluaciones del modelo."""

    st.subheader("Historial de evaluaciones")

    filas = []

    for evaluacion in evaluaciones:
        filas.append({
            "ID": evaluacion.get("EvaluacionID"),
            "Fecha": evaluacion.get("FechaEvaluacion"),
            "Dataset": evaluacion.get("Dataset"),
            "Tipo": evaluacion.get("TipoEvaluacion"),
            "Muestras": evaluacion.get("TotalMuestras"),
            "Accuracy (%)": (
                round(float(evaluacion["Accuracy"]) * 100, 2)
                if evaluacion.get("Accuracy") is not None
                else None
            ),
            "Precision (%)": (
                round(float(evaluacion["Precision"]) * 100, 2)
                if evaluacion.get("Precision") is not None
                else None
            ),
            "Recall (%)": (
                round(float(evaluacion["Recall"]) * 100, 2)
                if evaluacion.get("Recall") is not None
                else None
            ),
            "F1-Score (%)": (
                round(float(evaluacion["F1Score"]) * 100, 2)
                if evaluacion.get("F1Score") is not None
                else None
            )
        })

    st.dataframe(
        pd.DataFrame(filas),
        width="stretch",
        hide_index=True
    )


# ============================================================
# PANTALLA PRINCIPAL
# ============================================================

def mostrar_pantalla():
    """Muestra los modelos y sus evaluaciones registradas."""

    st.title("🧠 Modelos de inteligencia artificial")

    st.caption(
        "Consulta de modelos CNN y métricas de evaluación "
        "almacenadas en SmartParkingDB mediante FastAPI."
    )

    actualizar = st.button(
        "🔄 Actualizar información",
        type="primary"
    )

    if actualizar or "modelos_ia_datos" not in st.session_state:
        try:
            with st.spinner("Consultando modelos de IA..."):
                st.session_state.modelos_ia_datos = consultar_modelos()
                st.session_state.modelos_ia_evaluaciones = {}
        except (requests.RequestException, ValueError) as error:
            st.error(
                "No fue posible consultar los modelos de IA. "
                f"Detalle: {error}"
            )
            return

    modelos = st.session_state.get("modelos_ia_datos", [])

    if not modelos:
        st.info("No hay modelos registrados en SQL Server.")
        return

    opciones = {
        int(modelo["ModeloID"]): modelo
        for modelo in modelos
    }

    modelo_id = st.selectbox(
        "Selecciona un modelo",
        options=list(opciones.keys()),
        format_func=lambda identificador: (
            f"{opciones[identificador]['Nombre']} "
            f"- Versión {opciones[identificador]['Version']}"
        )
    )

    modelo = opciones[modelo_id]

    mostrar_informacion_modelo(modelo)

    st.divider()

    clave = f"modelo_{modelo_id}"

    if clave not in st.session_state.modelos_ia_evaluaciones:
        try:
            with st.spinner("Consultando evaluaciones..."):
                evaluaciones = consultar_evaluaciones(modelo_id)

            st.session_state.modelos_ia_evaluaciones[clave] = (
                evaluaciones
            )

        except (requests.RequestException, ValueError) as error:
            st.error(
                "No fue posible consultar las evaluaciones. "
                f"Detalle: {error}"
            )
            return

    evaluaciones = st.session_state.modelos_ia_evaluaciones[clave]

    if not evaluaciones:
        st.info(
            "El modelo seleccionado no tiene evaluaciones registradas."
        )
        return

    opciones_evaluacion = {
        int(evaluacion["EvaluacionID"]): evaluacion
        for evaluacion in evaluaciones
    }

    evaluacion_id = st.selectbox(
        "Selecciona una evaluación",
        options=list(opciones_evaluacion.keys()),
        format_func=lambda identificador: (
            f"Evaluación {identificador} - "
            f"{opciones_evaluacion[identificador]['TipoEvaluacion']} "
            f"- {opciones_evaluacion[identificador]['FechaEvaluacion']}"
        )
    )

    evaluacion = opciones_evaluacion[evaluacion_id]

    mostrar_metricas(evaluacion)

    st.divider()

    mostrar_matriz_confusion(evaluacion)

    st.divider()

    mostrar_historial(evaluaciones)

    observaciones = evaluacion.get("Observaciones")
    if observaciones:
        with st.expander("Observaciones de la evaluación"):
            st.write(observaciones)


mostrar_pantalla()
