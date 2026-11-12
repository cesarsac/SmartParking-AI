
"""
SMARTPARKING AI
Módulo: Etiquetado manual de puestos

Objetivo:
Permitir que un usuario clasifique imágenes de puestos
como LIBRE (0) u OCUPADO (1).

Funcionalidades:
- Visualización de imágenes.
- Navegación entre muestras.
- Guardado automático de etiquetas.
- Recuperación del progreso.
- Indicadores del dataset.

Este módulo NO entrena ni ejecuta la CNN.
"""

import csv
from pathlib import Path
from html import escape
import streamlit as st


# ============================================================
# CONFIGURACIÓN DE RUTAS
# ============================================================

RAIZ = Path(__file__).resolve().parent.parent

RUTA_DATASET = RAIZ / "datalake" / "dataset"

RUTA_IMAGENES = RUTA_DATASET / "imagenes"

RUTA_CSV = RUTA_DATASET / "etiquetas.csv"

COLUMNAS = [
    "Archivo",
    "Puesto",
    "Momento",
    "Fotograma",
    "TiempoSegundos",
    "Etiqueta"
]


# ============================================================
# CONFIGURACIÓN DE LA INTERFAZ
# ============================================================

st.set_page_config(
    page_title="SmartParking AI - Etiquetado",
    page_icon="🚗",
    layout="wide"
)


# ============================================================
# FUNCIÓN 1: CARGAR DATASET
# ============================================================

def cargar_dataset():
    """
    Lee el CSV existente y recupera las etiquetas
    guardadas en sesiones anteriores.
    """

    if not RUTA_CSV.is_file():
        st.error("No existe el archivo etiquetas.csv.")
        st.stop()

    with open(
        RUTA_CSV,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as archivo:

        lector = csv.DictReader(archivo)
        registros = list(lector)

    return registros


# ============================================================
# FUNCIÓN 2: GUARDAR ETIQUETAS
# ============================================================

def guardar_dataset(registros):
    """
    Guarda todas las etiquetas en el archivo CSV.

    Utiliza un archivo temporal para evitar dejar
    un CSV incompleto si falla la escritura.
    """

    temporal = RUTA_CSV.with_suffix(".tmp")

    with open(
        temporal,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=COLUMNAS
        )

        escritor.writeheader()
        escritor.writerows(registros)

    temporal.replace(RUTA_CSV)


# ============================================================
# FUNCIÓN 3: ACTUALIZAR ETIQUETA
# ============================================================

def asignar_etiqueta(valor):
    """
    Asigna la etiqueta a la imagen actual,
    guarda el CSV y avanza a la siguiente imagen.
    """

    indice = st.session_state.indice_actual

    st.session_state.registros[indice]["Etiqueta"] = str(valor)

    guardar_dataset(st.session_state.registros)

    if indice < len(st.session_state.registros) - 1:
        st.session_state.indice_actual += 1


# ============================================================
# FUNCIÓN 4: NAVEGAR ENTRE IMÁGENES
# ============================================================

def cambiar_imagen(desplazamiento):
    """
    Permite avanzar o retroceder entre imágenes
    sin modificar sus etiquetas.
    """

    nuevo_indice = (
        st.session_state.indice_actual + desplazamiento
    )

    st.session_state.indice_actual = max(
        0,
        min(
            nuevo_indice,
            len(st.session_state.registros) - 1
        )
    )


# ============================================================
# INICIALIZACIÓN DE LA SESIÓN
# ============================================================

if "registros" not in st.session_state:
    st.session_state.registros = cargar_dataset()

if "indice_actual" not in st.session_state:
    st.session_state.indice_actual = 0

registros = st.session_state.registros

if not registros:
    st.warning("El dataset no contiene imágenes.")
    st.stop()


# ============================================================
# CABECERA E INDICADORES
# ============================================================

st.title("🚗 SmartParking AI")
st.subheader("Etiquetado manual de puestos")

st.caption(
    "Clasifica las imágenes para preparar el "
    "entrenamiento de la red neuronal CNN."
)

total = len(registros)

ocupados = sum(
    r["Etiqueta"] == "1" for r in registros
)

libres = sum(
    r["Etiqueta"] == "0" for r in registros
)

etiquetados = ocupados + libres

pendientes = total - etiquetados

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total de imágenes", total)
col2.metric("Etiquetadas", etiquetados)
col3.metric("Ocupados", ocupados)
col4.metric("Libres", libres)

st.progress(etiquetados / total)

st.caption(
    f"Progreso: {etiquetados}/{total} imágenes. "
    f"Pendientes: {pendientes}"
)

st.divider()


# ============================================================
# VISUALIZACIÓN DE LA IMAGEN ACTUAL
# ============================================================

indice = st.session_state.indice_actual

registro = registros[indice]

ruta_imagen = RUTA_IMAGENES / registro["Archivo"]

st.markdown(
    f"### Imagen {indice + 1} de {total}"
)

st.write(
    f"**Puesto:** {registro['Puesto']} | "
    f"**Momento:** {registro['Momento']} | "
    f"**Tiempo:** {registro['TiempoSegundos']} segundos"
)

if not ruta_imagen.is_file():
    st.error(
        f"No se encontró la imagen: {ruta_imagen.name}"
    )
    st.stop()

# La imagen se amplía visualmente sin alterar
# el archivo original ni sus píxeles.
st.image(
    str(ruta_imagen),
    width=420
)


# ============================================================
# ESTADO DE ETIQUETADO
# ============================================================

etiqueta_actual = registro["Etiqueta"]

if etiqueta_actual == "1":
    st.success("Etiqueta actual: OCUPADO (1)")
elif etiqueta_actual == "0":
    st.info("Etiqueta actual: LIBRE (0)")
else:
    st.warning("Imagen pendiente de etiquetar")


# ============================================================
# BOTONES DE CLASIFICACIÓN
# ============================================================

st.markdown("### Clasificar imagen")

col_libre, col_ocupado = st.columns(2)

with col_libre:
    st.button(
        "🟢 LIBRE (0)",
        use_container_width=True,
        on_click=asignar_etiqueta,
        args=(0,)
    )

with col_ocupado:
    st.button(
        "🔴 OCUPADO (1)",
        use_container_width=True,
        on_click=asignar_etiqueta,
        args=(1,)
    )


# ============================================================
# NAVEGACIÓN
# ============================================================

st.divider()

anterior, siguiente = st.columns(2)

with anterior:
    st.button(
        "⬅️ Anterior",
        use_container_width=True,
        disabled=(indice == 0),
        on_click=cambiar_imagen,
        args=(-1,)
    )

with siguiente:
    st.button(
        "Siguiente ➡️",
        use_container_width=True,
        disabled=(indice == total - 1),
        on_click=cambiar_imagen,
        args=(1,)
    )



# ============================================================
# INFORMACIÓN DEL DATASET
# ============================================================

with st.expander("Ver información del dataset"):

    # Construimos una tabla HTML sin utilizar Pandas.
    # Escapamos los valores para mostrarlos como texto seguro.

    columnas = [
        "Archivo",
        "Puesto",
        "Momento",
        "Fotograma",
        "TiempoSegundos",
        "Etiqueta"
    ]

    encabezados = "".join(
        f"<th>{escape(columna)}</th>"
        for columna in columnas
    )

    filas = ""

    for registro in registros:

        celdas = "".join(
            f"<td>{escape(str(registro.get(columna, '')))}</td>"
            for columna in columnas
        )

        filas += f"<tr>{celdas}</tr>"

    tabla_html = f"""
    <div style="overflow-x:auto;">
        <table style="
            width:100%;
            border-collapse:collapse;
            font-size:14px;
        ">
            <thead>
                <tr>{encabezados}</tr>
            </thead>
            <tbody>
                {filas}
            </tbody>
        </table>
    </div>
    """

    st.markdown(
        tabla_html,
        unsafe_allow_html=True
    )


st.caption(
    "Las etiquetas se guardan automáticamente "
    "en datalake/dataset/etiquetas.csv"
)
