
"""
SMARTPARKING AI
Módulo: Historial de ejecuciones CNN.

Responsabilidades:
1. Consultar las ejecuciones registradas en SQL Server
   mediante la API FastAPI.
2. Mostrar indicadores generales de procesamiento.
3. Consultar las detecciones de una ejecución.
4. Presentar resultados con una interfaz legible.
"""

import os

import pandas as pd
import requests
import streamlit as st

from dotenv import load_dotenv
from pathlib import Path


# ============================================================
# CONFIGURACIÓN
# ============================================================

RUTA_PROYECTO = Path(__file__).resolve().parents[1]

load_dotenv(RUTA_PROYECTO / ".env")

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

LIMITE_EJECUCIONES = 50
LIMITE_DETECCIONES = 200
TIMEOUT_API = 15


# ============================================================
# ESTILOS ESPECÍFICOS DEL HISTORIAL
# ============================================================

st.markdown(
    """
    <style>

    .titulo-historial {
        font-size: 32px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .descripcion-historial {
        font-size: 18px;
        opacity: 0.75;
        margin-bottom: 20px;
    }

    .subtitulo-historial {
        font-size: 24px;
        font-weight: 650;
        margin-top: 15px;
        margin-bottom: 15px;
    }

    div[data-testid="stMetric"] {
        padding: 18px 20px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] p {
        font-size: 17px !important;
    }

    div[data-testid="stMetricValue"] {
        font-size: 32px !important;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# FUNCIONES DE CONSULTA API
# ============================================================

def consultar_api(endpoint, parametros=None):
    """
    Realiza una consulta GET al backend FastAPI.

    Retorna el JSON de respuesta.
    Genera una excepción si la API no responde.
    """

    url = f"{BACKEND_URL}{endpoint}"

    respuesta = requests.get(
        url,
        params=parametros,
        timeout=TIMEOUT_API
    )

    respuesta.raise_for_status()

    return respuesta.json()


def consultar_ejecuciones():
    """Obtiene las últimas ejecuciones registradas."""

    return consultar_api(
        "/api/ejecuciones/",
        {"limite": LIMITE_EJECUCIONES}
    )


def consultar_detecciones(ejecucion_id):
    """Obtiene las detecciones de una ejecución."""

    return consultar_api(
        "/api/detecciones/",
        {
            "ejecucion_id": ejecucion_id,
            "limite": LIMITE_DETECCIONES
        }
    )


# ============================================================
# FUNCIONES DE FORMATO
# ============================================================

def formatear_fecha(valor):
    """Convierte una fecha ISO a formato legible."""

    if not valor:
        return ""

    fecha = pd.to_datetime(
        valor,
        errors="coerce"
    )

    if pd.isna(fecha):
        return str(valor)

    return fecha.strftime("%Y-%m-%d %H:%M:%S")


def preparar_tabla_ejecuciones(ejecuciones):
    """Construye la tabla de ejecuciones."""

    registros = []

    for ejecucion in ejecuciones:

        registros.append({
            "ID": ejecucion.get("EjecucionID"),
            "Video": ejecucion.get("NombreVideo"),
            "Fecha inicio": formatear_fecha(
                ejecucion.get("FechaInicio")
            ),
            "Fecha fin": formatear_fecha(
                ejecucion.get("FechaFin")
            ),
            "Estado": ejecucion.get("Estado"),
            "Detecciones": ejecucion.get(
                "TotalDetecciones",
                0
            )
        })

    return pd.DataFrame(
        registros,
        columns=[
            "ID",
            "Video",
            "Fecha inicio",
            "Fecha fin",
            "Estado",
            "Detecciones"
        ]
    )


def preparar_tabla_detecciones(detecciones):
    """Construye la tabla de detecciones CNN."""

    registros = []

    for deteccion in detecciones:

        confianza = deteccion.get("Confianza")

        if confianza is not None:
            confianza = round(
                float(confianza) * 100,
                2
            )

        registros.append({
            "Detección ID": deteccion.get(
                "DeteccionID"
            ),
            "Puesto": deteccion.get("Puesto"),
            "Estado": deteccion.get(
                "EstadoDetectado"
            ),
            "Confianza (%)": confianza,
            "Fotograma": deteccion.get(
                "Fotograma"
            ),
            "Fecha detección": formatear_fecha(
                deteccion.get("FechaDeteccion")
            )
        })

    return pd.DataFrame(
        registros,
        columns=[
            "Detección ID",
            "Puesto",
            "Estado",
            "Confianza (%)",
            "Fotograma",
            "Fecha detección"
        ]
    )


# ============================================================
# ENCABEZADO PRINCIPAL
# ============================================================

st.markdown(
    '<div class="titulo-historial">'
    '📊 Historial de ejecuciones CNN'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="descripcion-historial">'
    'Consulta de los análisis realizados por SmartParking AI '
    'y almacenados en SQL Server mediante FastAPI.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# BOTÓN DE ACTUALIZACIÓN
# ============================================================

if st.button(
    "🔄 Actualizar información",
    use_container_width=False
):
    st.rerun()


# ============================================================
# CONSULTAR EJECUCIONES
# ============================================================

try:

    datos_ejecuciones = consultar_ejecuciones()

except requests.RequestException as error:

    st.error(
        "No fue posible consultar el historial de ejecuciones. "
        "Verifica que FastAPI esté funcionando."
    )

    st.code(
        str(error),
        language="text"
    )

    st.stop()


ejecuciones = datos_ejecuciones.get(
    "ejecuciones",
    []
)


# ============================================================
# VALIDACIÓN DE RESULTADOS
# ============================================================

if not ejecuciones:

    st.info(
        "Todavía no existen ejecuciones registradas."
    )

    st.stop()


# ============================================================
# INDICADORES GENERALES
# ============================================================

st.markdown(
    '<div class="subtitulo-historial">'
    'Resumen general'
    '</div>',
    unsafe_allow_html=True
)


total_ejecuciones = len(ejecuciones)

total_finalizadas = sum(
    1
    for ejecucion in ejecuciones
    if ejecucion.get("Estado") == "FINALIZADO"
)

total_fallidas = sum(
    1
    for ejecucion in ejecuciones
    if ejecucion.get("Estado") == "FALLIDO"
)

total_detecciones = sum(
    int(ejecucion.get("TotalDetecciones") or 0)
    for ejecucion in ejecuciones
)


col1, col2, col3, col4 = st.columns(
    4,
    gap="medium"
)

with col1:
    st.metric(
        "Ejecuciones",
        total_ejecuciones
    )

with col2:
    st.metric(
        "Finalizadas",
        total_finalizadas
    )

with col3:
    st.metric(
        "Fallidas",
        total_fallidas
    )

with col4:
    st.metric(
        "Detecciones",
        total_detecciones
    )


st.caption(
    "Los indicadores corresponden a las últimas "
    f"{LIMITE_EJECUCIONES} ejecuciones consultadas."
)


# ============================================================
# TABLA DE EJECUCIONES
# ============================================================

st.divider()

st.markdown(
    '<div class="subtitulo-historial">'
    'Ejecuciones registradas'
    '</div>',
    unsafe_allow_html=True
)


tabla_ejecuciones = preparar_tabla_ejecuciones(
    ejecuciones
)


st.dataframe(
    tabla_ejecuciones,
    use_container_width=True,
    hide_index=True,
    height=240,
    row_height=42,
    column_config={
        "ID": st.column_config.NumberColumn(
            "ID",
            width="small",
            format="%d"
        ),
        "Video": st.column_config.TextColumn(
            "Video",
            width="medium"
        ),
        "Fecha inicio": st.column_config.TextColumn(
            "Fecha inicio",
            width="medium"
        ),
        "Fecha fin": st.column_config.TextColumn(
            "Fecha fin",
            width="medium"
        ),
        "Estado": st.column_config.TextColumn(
            "Estado",
            width="medium"
        ),
        "Detecciones": st.column_config.NumberColumn(
            "Detecciones",
            width="small",
            format="%d"
        )
    }
)


# ============================================================
# DETALLE DE UNA EJECUCIÓN
# ============================================================

st.divider()

st.markdown(
    '<div class="subtitulo-historial">'
    'Detalle de una ejecución'
    '</div>',
    unsafe_allow_html=True
)


# Crear opciones del selector.
opciones_ejecuciones = {
    (
        f"Ejecución {ejecucion['EjecucionID']} "
        f"- {ejecucion['NombreVideo']}"
    ): ejecucion
    for ejecucion in ejecuciones
}


opcion_seleccionada = st.selectbox(
    "Selecciona una ejecución",
    options=list(
        opciones_ejecuciones.keys()
    )
)


ejecucion_seleccionada = opciones_ejecuciones[
    opcion_seleccionada
]


ejecucion_id = ejecucion_seleccionada[
    "EjecucionID"
]


# ============================================================
# INDICADORES DE LA EJECUCIÓN
# ============================================================

col1, col2, col3 = st.columns(
    3,
    gap="medium"
)

with col1:
    st.metric(
        "Ejecución seleccionada",
        ejecucion_id
    )

with col2:
    st.metric(
        "Estado",
        ejecucion_seleccionada.get(
            "Estado",
            "DESCONOCIDO"
        )
    )

with col3:
    st.metric(
        "Detecciones registradas",
        ejecucion_seleccionada.get(
            "TotalDetecciones",
            0
        )
    )


# ============================================================
# CONSULTAR DETECCIONES
# ============================================================

try:

    datos_detecciones = consultar_detecciones(
        ejecucion_id
    )

except requests.RequestException as error:

    st.error(
        "No fue posible consultar las detecciones "
        "de la ejecución seleccionada."
    )

    st.code(
        str(error),
        language="text"
    )

    st.stop()


detecciones = datos_detecciones.get(
    "detecciones",
    []
)


# ============================================================
# TABLA DE DETECCIONES
# ============================================================

st.markdown(
    '<div class="subtitulo-historial">'
    'Detecciones registradas'
    '</div>',
    unsafe_allow_html=True
)


if not detecciones:

    st.info(
        "La ejecución seleccionada no tiene "
        "detecciones registradas."
    )

else:

    tabla_detecciones = preparar_tabla_detecciones(
        detecciones
    )

    st.dataframe(
        tabla_detecciones,
        use_container_width=True,
        hide_index=True,
        height=480,
        row_height=42,
        column_config={
            "Detección ID": st.column_config.NumberColumn(
                "Detección ID",
                width="small",
                format="%d"
            ),
            "Puesto": st.column_config.TextColumn(
                "Puesto",
                width="small"
            ),
            "Estado": st.column_config.TextColumn(
                "Estado",
                width="medium"
            ),
            "Confianza (%)": st.column_config.NumberColumn(
                "Confianza (%)",
                width="medium",
                format="%.2f"
            ),
            "Fotograma": st.column_config.NumberColumn(
                "Fotograma",
                width="small",
                format="%d"
            ),
            "Fecha detección": st.column_config.TextColumn(
                "Fecha detección",
                width="medium"
            )
        }
    )

    st.caption(
        f"Registros recibidos: {len(detecciones)}. "
        f"La consulta admite hasta "
        f"{LIMITE_DETECCIONES} detecciones "
        "por ejecución."
    )
