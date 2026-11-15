
"""
SMARTPARKING AI
Módulo: Estilos visuales globales de Streamlit.

Responsabilidad:
- Unificar tipografía y tamaños.
- Mejorar legibilidad de tablas.
- Ajustar menú lateral.
- Optimizar distribución del contenido.
"""

import streamlit as st


def aplicar_estilos_globales():
    """Aplica los estilos comunes de SmartParking AI."""

    st.markdown(
        """
        <style>

        /* ==========================================
           CONTENEDOR PRINCIPAL
        ========================================== */

        .block-container {
            max-width: 1700px;
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }

        /* ==========================================
           TIPOGRAFÍA GENERAL
        ========================================== */

        html, body,
        [data-testid="stAppViewContainer"] {
            font-size: 18px;
        }

        .stMarkdown p,
        .stMarkdown li {
            font-size: 18px;
            line-height: 1.6;
        }

        h1 {
            font-size: 32px !important;
            font-weight: 700 !important;
        }

        h2 {
            font-size: 26px !important;
            font-weight: 650 !important;
        }

        h3 {
            font-size: 23px !important;
            font-weight: 600 !important;
        }

        /* ==========================================
           MENÚ LATERAL
        ========================================== */

        [data-testid="stSidebar"] {
            min-width: 270px;
        }

        [data-testid="stSidebar"] .stMarkdown p {
            font-size: 18px !important;
        }

        [data-testid="stSidebarNav"] span,
        [data-testid="stSidebarNav"] a,
        [data-testid="stSidebarNav"] p {
            font-size: 18px !important;
        }

        /* ==========================================
           BOTONES
        ========================================== */

        .stButton button {
            min-height: 44px;
            font-size: 17px !important;
            font-weight: 500;
            padding: 0.5rem 1rem;
        }

        /* ==========================================
           SELECTORES Y ENTRADAS
        ========================================== */

        [data-testid="stWidgetLabel"] p {
            font-size: 17px !important;
            font-weight: 500;
        }

        [data-baseweb="select"] {
            font-size: 17px !important;
        }

        [data-baseweb="select"] * {
            font-size: 17px !important;
        }

        input, textarea {
            font-size: 17px !important;
        }

        /* ==========================================
           INDICADORES
        ========================================== */

        [data-testid="stMetricLabel"] p {
            font-size: 17px !important;
        }

        [data-testid="stMetricValue"] {
            font-size: 32px !important;
            font-weight: 650;
        }

        /* ==========================================
           TABLAS STREAMLIT
        ========================================== */

        [data-testid="stDataFrame"] {
            font-size: 17px;
        }

        [data-testid="stDataFrame"] canvas {
            border-radius: 6px;
        }

        /* ==========================================
           TEXTOS SECUNDARIOS
        ========================================== */

        .stCaption p,
        [data-testid="stCaptionContainer"] p {
            font-size: 15px !important;
            line-height: 1.5;
        }

        /* ==========================================
           SEPARADORES
        ========================================== */

        hr {
            margin-top: 1rem !important;
            margin-bottom: 1rem !important;
        }

        /* ==========================================
           PANTALLAS PEQUEÑAS
        ========================================== */

        @media (max-width: 768px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }

            h1 {
                font-size: 27px !important;
            }

            h2 {
                font-size: 23px !important;
            }
        }

        </style>
        """,
        unsafe_allow_html=True
    )
