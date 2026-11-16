
"""
SMARTPARKING AI
Módulo: Etiquetado manual de puestos.

Permite etiquetar imágenes de:
- demo.mp4: dataset de entrenamiento.
- demo1.mp4: dataset de evaluación independiente.

No entrena ni ejecuta modelos.
"""

import csv
import os
import tempfile
from pathlib import Path
from html import escape

import streamlit as st


# ============================================================
# CONFIGURACIÓN DE RUTAS
# ============================================================

RAIZ = Path(__file__).resolve().parent.parent

DATASETS = {
    "Entrenamiento — demo.mp4": (
        RAIZ / "datalake" / "dataset"
    ),
    "Evaluación — demo1.mp4": (
        RAIZ / "datalake" / "dataset_evaluacion_demo1"
    ),
}

COLUMNAS = [
    "Archivo",
    "Puesto",
    "Momento",
    "Fotograma",
    "TiempoSegundos",
    "Etiqueta",
]


# ============================================================
# FUNCIONES DEL DATASET
# ============================================================

def cargar_dataset(ruta_csv):
    """Recupera las etiquetas guardadas del dataset elegido."""

    if not ruta_csv.is_file():
        raise FileNotFoundError(
            f"No existe el archivo: {ruta_csv}"
        )

    with ruta_csv.open(
        "r", encoding="utf-8-sig", newline=""
    ) as archivo:
        lector = csv.DictReader(archivo)

        if lector.fieldnames is None or any(
            columna not in lector.fieldnames
            for columna in COLUMNAS
        ):
            raise ValueError(
                "El CSV no contiene las columnas esperadas."
            )

        registros = list(lector)

    if len({
        registro["Archivo"] for registro in registros
    }) != len(registros):
        raise ValueError(
            "Existen archivos duplicados en el CSV."
        )

    return registros


def guardar_dataset(registros, ruta_csv):
    """Guarda las etiquetas mediante reemplazo atómico."""

    temporal = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=ruta_csv.parent,
            prefix="etiquetas_",
            suffix=".tmp",
            delete=False,
        ) as archivo:
            temporal = Path(archivo.name)

            escritor = csv.DictWriter(
                archivo,
                fieldnames=COLUMNAS,
            )
            escritor.writeheader()
            escritor.writerows(registros)

        os.replace(temporal, ruta_csv)

    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)


# ============================================================
# FUNCIONES DE ETIQUETADO Y NAVEGACIÓN
# ============================================================

def asignar_etiqueta(valor):
    """Guarda una etiqueta y avanza a la siguiente imagen."""

    indice = st.session_state.indice_actual
    registros = st.session_state.registros

    etiqueta_anterior = registros[indice]["Etiqueta"]

    registros[indice]["Etiqueta"] = str(valor)

    try:
        guardar_dataset(
            registros,
            st.session_state.ruta_csv_activa,
        )
    except Exception:
        registros[indice]["Etiqueta"] = etiqueta_anterior
        raise

    if indice < len(registros) - 1:
        st.session_state.indice_actual += 1


def cambiar_imagen(desplazamiento):
    """Navega sin modificar las etiquetas."""

    nuevo_indice = (
        st.session_state.indice_actual + desplazamiento
    )

    st.session_state.indice_actual = max(
        0,
        min(
            nuevo_indice,
            len(st.session_state.registros) - 1,
        ),
    )


# ============================================================
# SELECCIÓN DEL DATASET
# ============================================================

st.title("🚗 SmartParking AI")
st.subheader("Etiquetado manual de puestos")

seleccion = st.selectbox(
    "Seleccionar conjunto de imágenes",
    options=list(DATASETS),
    index=0,
    key="selector_dataset_etiquetado",
)

ruta_dataset = DATASETS[seleccion]
ruta_csv = ruta_dataset / "etiquetas.csv"
ruta_imagenes = ruta_dataset / "imagenes"

# Identificar el dataset seleccionado y recargar sus datos
# cuando el usuario cambia entre entrenamiento y evaluación.

identificador = str(ruta_csv.resolve())

if (
    st.session_state.get("dataset_activo") != identificador
    or "registros" not in st.session_state
):
    try:
        registros_cargados = cargar_dataset(ruta_csv)
    except (OSError, ValueError) as error:
        st.error(f"No se pudo cargar el dataset: {error}")
        st.stop()

    st.session_state.registros = registros_cargados
    st.session_state.indice_actual = 0
    st.session_state.dataset_activo = identificador

st.session_state.ruta_csv_activa = ruta_csv

registros = st.session_state.registros

if not registros:
    st.warning("El dataset no contiene imágenes.")
    st.stop()

if seleccion.startswith("Evaluación"):
    st.info(
        "Dataset independiente de evaluación. "
        "Estas etiquetas no se utilizarán para entrenar "
        "la CNN existente."
    )
else:
    st.caption(
        "Dataset utilizado para entrenamiento "
        "y validación cruzada."
    )


# ============================================================
# INDICADORES
# ============================================================

total = len(registros)

ocupados = sum(
    registro["Etiqueta"] == "1"
    for registro in registros
)

libres = sum(
    registro["Etiqueta"] == "0"
    for registro in registros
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
# VISUALIZACIÓN DE LA IMAGEN
# ============================================================

indice = st.session_state.indice_actual
registro = registros[indice]

ruta_imagen = ruta_imagenes / registro["Archivo"]

st.markdown(f"### Imagen {indice + 1} de {total}")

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

st.image(
    str(ruta_imagen),
    width=420,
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
        args=(0,),
    )

with col_ocupado:
    st.button(
        "🔴 OCUPADO (1)",
        use_container_width=True,
        on_click=asignar_etiqueta,
        args=(1,),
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
        args=(-1,),
    )

with siguiente:
    st.button(
        "Siguiente ➡️",
        use_container_width=True,
        disabled=(indice == total - 1),
        on_click=cambiar_imagen,
        args=(1,),
    )


# ============================================================
# INFORMACIÓN DEL DATASET
# ============================================================

with st.expander("Ver información del dataset"):

    encabezados = "".join(
        f"<th>{escape(columna)}</th>"
        for columna in COLUMNAS
    )

    filas = ""

    for fila in registros:
        celdas = "".join(
            f"<td>{escape(str(fila.get(columna, '')))}</td>"
            for columna in COLUMNAS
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
        unsafe_allow_html=True,
    )


st.caption(
    f"Las etiquetas se guardan automáticamente en: "
    f"{ruta_csv.relative_to(RAIZ)}"
)
