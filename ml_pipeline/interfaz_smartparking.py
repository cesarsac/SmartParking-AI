
# ============================================================
# SMARTPARKING AI - NAVEGACIÓN PRINCIPAL STREAMLIT
# Archivo: interfaz_smartparking.py
# ============================================================
#
# RESPONSABILIDAD:
# Centralizar la navegación de SmartParking AI.
#
# PANTALLAS:
# 1. Etiquetado de puestos.
# 2. Análisis de video CNN.
# 3. Ocupación actual.
# 4. Historial de ejecuciones.
# 5. Modelos de IA.
# 6. Evaluación de modelos.
# ============================================================

import streamlit as st


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

st.set_page_config(
    page_title="SmartParking AI",
    page_icon="🚗",
    layout="wide"
)


# ============================================================
# DEFINICIÓN DE PÁGINAS
# ============================================================

paginas = {
    "Inteligencia Artificial": [

        st.Page(
            "etiquetar_puestos.py",
            title="Etiquetado de puestos",
            icon="🏷️"
        ),

        st.Page(
            "interfaz_analisis_cnn.py",
            title="Análisis de video CNN",
            icon="🎥"
        ),

        st.Page(
            "interfaz_ocupacion_actual.py",
            title="Ocupación actual",
            icon="🚗"
        ),

        st.Page(
            "interfaz_historial_ejecuciones.py",
            title="Historial de ejecuciones",
            icon="📊"
        ),

        st.Page(
            "interfaz_modelos_ia.py",
            title="Modelos de IA",
            icon="🧠"
        ),

        # Evaluación comparativa mediante validación cruzada.
        st.Page(
            "interfaz_evaluacion_modelos.py",
            title="Evaluación de modelos",
            icon="📈"
        )

    ]
}


# ============================================================
# NAVEGACIÓN
# ============================================================

navegacion = st.navigation(
    paginas,
    position="sidebar"
)

navegacion.run()
