"""
SmartParking AI
Interfaz principal de navegación Streamlit.

Permite acceder a las funcionalidades de:
- Etiquetado manual de puestos.
- Procesamiento de video mediante CNN.
"""

import streamlit as st


st.set_page_config(
    page_title="SmartParking AI",
    page_icon="🚗",
    layout="wide"
)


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
        )
    ]
}


navegacion = st.navigation(
    paginas,
    position="sidebar"
)

navegacion.run()
