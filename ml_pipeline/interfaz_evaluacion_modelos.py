
"""
SMARTPARKING AI
Módulo: Interfaz de evaluación de modelos.

- Consulta los resultados de validación cruzada guardados.
- Ejecuta una nueva evaluación cuando el usuario lo solicita.
- Compara CNN y Regresión Logística.
- Presenta indicadores, gráficas y matrices de confusión.
- No modifica los modelos de producción.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from ml_pipeline.validacion_cruzada_modelos import (
    ejecutar_validacion_cruzada,
    RUTA_RESULTADOS_EVALUACION,
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

st.set_page_config(
    page_title="SmartParking AI - Evaluación",
    page_icon="📊",
    layout="wide",
)

NOMBRES_MODELOS = {
    "CNN": "CNN",
    "Regresion_Logistica": "Regresión Logística",
}

RUTA_EVALUACION_INDEPENDIENTE = (
    Path(__file__).resolve().parents[1]
    / "datalake" / "resultados" / "evaluacion_video_independiente.json"
)

METRICAS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
]


# ============================================================
# CARGAR RESULTADOS
# ============================================================

def cargar_resultados():
    if not RUTA_RESULTADOS_EVALUACION.is_file():
        return None

    with RUTA_RESULTADOS_EVALUACION.open(
        "r", encoding="utf-8"
    ) as archivo:
        return json.load(archivo)


# ============================================================
# PREPARAR DATOS PARA GRÁFICAS
# ============================================================

def cargar_evaluacion_independiente():
    """Lee el resultado existente; no ejecuta entrenamiento."""
    if not RUTA_EVALUACION_INDEPENDIENTE.is_file():
        return None
    with RUTA_EVALUACION_INDEPENDIENTE.open("r", encoding="utf-8") as archivo:
        return json.load(archivo)


def mostrar_evaluacion_independiente():
    """Muestra métricas y predicciones del segundo video."""
    st.divider()
    st.header("Evaluación con video independiente — demo1.mp4")
    st.caption(
        "Se evalúa la CNN ya entrenada con imágenes estabilizadas y "
        "etiquetadas de otro video. No se vuelve a entrenar el modelo."
    )

    try:
        resultado = cargar_evaluacion_independiente()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        st.error(f"No se pudo leer la evaluación independiente: {error}")
        return

    if resultado is None:
        st.info(
            "Todavía no existe una evaluación independiente. "
            "Ejecuta: python -m ml_pipeline.evaluar_video_independiente"
        )
        return

    try:
        metricas = resultado["Metricas"]
        matriz = metricas["MatrizConfusion"]
        predicciones = resultado["Predicciones"]
        cantidad = resultado["TotalImagenes"]
        aciertos = resultado["TotalCorrectas"]
        errores = resultado["TotalErrores"]
        valores = [float(metricas[clave]) for clave in METRICAS]
        if len(matriz) != 2 or any(len(fila) != 2 for fila in matriz):
            raise ValueError("Matriz de confusión inválida")
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"El JSON independiente tiene datos incompletos: {error}")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Imágenes evaluadas", cantidad)
    col2.metric("Puestos", resultado.get("TotalPuestos", "N/D"))
    col3.metric("Aciertos", aciertos)
    col4.metric("Errores", errores)

    cols = st.columns(4)
    for columna, nombre, valor in zip(cols, METRICAS, valores):
        columna.metric(nombre, f"{valor:.2f}%")

    st.caption(
        f"Modelo: CNN | Video: {resultado.get('VideoEvaluacion', 'demo1.mp4')} | "
        f"Fecha: {resultado.get('FechaEvaluacion', 'N/D')}"
    )

    st.markdown("### Métricas del video independiente")
    izquierda, _ = st.columns([2, 1])
    with izquierda:
        tabla_metricas = pd.DataFrame({
            "Métrica": METRICAS,
            "Resultado (%)": valores,
        })
        st.bar_chart(
            tabla_metricas,
            x="Métrica",
            y="Resultado (%)",
            y_label="Porcentaje (%)",
            color="#4D96F5",
            use_container_width=True,
        )

    st.markdown("### Matriz de confusión — CNN")
    izquierda, _ = st.columns([2, 1])
    with izquierda:
        mostrar_matriz_confusion("Video independiente", matriz)
    st.caption(
        "Filas: etiquetas reales. Columnas: predicciones. "
        "LIBRE = 0; OCUPADO = 1."
    )

    with st.expander("Ver predicciones por imagen"):
        tabla = pd.DataFrame(predicciones)
        if not tabla.empty:
            columnas = [
                "Puesto", "Momento", "Fotograma", "Archivo",
                "EstadoReal", "EstadoPredicho", "Correcto",
                "ProbabilidadLibre", "ProbabilidadOcupado",
            ]
            columnas = [col for col in columnas if col in tabla.columns]
            st.dataframe(
                tabla[columnas],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No hay predicciones individuales guardadas.")

    st.download_button(
        "⬇️ Descargar evaluación independiente en JSON",
        data=json.dumps(resultado, ensure_ascii=False, indent=4),
        file_name="evaluacion_video_independiente.json",
        mime="application/json",
        use_container_width=True,
        key="descargar_evaluacion_independiente",
    )


def preparar_datos_particiones(evaluacion, metrica):
    filas = []

    for particion in evaluacion["Particiones"]:
        filas.append({
            "Partición": str(particion["Particion"]),
            "CNN": (
                particion["Metricas"]["CNN"][metrica] * 100
            ),
            "Regresión Logística": (
                particion["Metricas"][
                    "Regresion_Logistica"
                ][metrica] * 100
            ),
        })

    return pd.DataFrame(filas)


def preparar_promedios(evaluacion):
    filas = []

    for metrica in METRICAS:
        filas.append({
            "Métrica": metrica,
            "CNN": (
                evaluacion["Modelos"]["CNN"][
                    "Promedios"
                ][metrica] * 100
            ),
            "Regresión Logística": (
                evaluacion["Modelos"][
                    "Regresion_Logistica"
                ]["Promedios"][metrica] * 100
            ),
        })

    return pd.DataFrame(filas)


# ============================================================
# MATRIZ DE CONFUSIÓN
# ============================================================

def mostrar_matriz_confusion(nombre, matriz):
    st.markdown(f"**{nombre}**")

    tabla = pd.DataFrame(
        matriz,
        index=["Real LIBRE", "Real OCUPADO"],
        columns=[
            "Predicho LIBRE",
            "Predicho OCUPADO",
        ],
    )

    st.dataframe(
        tabla,
        use_container_width=True,
    )


# ============================================================
# CABECERA
# ============================================================

st.title("📊 SmartParking AI")
st.subheader("Evaluación de modelos de inteligencia artificial")

st.caption(
    "Comparación de CNN y Regresión Logística "
    "mediante validación cruzada por puestos."
)


# ============================================================
# EJECUTAR NUEVA EVALUACIÓN
# ============================================================

st.markdown("### Ejecutar evaluación")

st.info(
    "La evaluación utiliza cinco particiones. "
    "Cada partición entrena una CNN y una Regresión "
    "Logística independientes. Los modelos de "
    "producción no se modifican."
)

if st.button(
    "▶️ Ejecutar nueva evaluación",
    type="primary",
    use_container_width=True,
):
    try:
        with st.spinner(
            "Ejecutando validación cruzada. "
            "Este proceso puede tardar varios minutos..."
        ):
            ejecutar_validacion_cruzada()

        st.success(
            "Evaluación finalizada y resultados actualizados."
        )

    except Exception as error:
        st.error(
            f"No fue posible completar la evaluación: {error}"
        )


# ============================================================
# CONSULTAR RESULTADOS
# ============================================================

try:
    evaluacion = cargar_resultados()
except (OSError, ValueError, KeyError) as error:
    st.error(f"No se pudieron cargar los resultados: {error}")
    st.stop()

if evaluacion is None:
    st.warning(
        "Todavía no existen resultados guardados. "
        "Ejecuta la validación cruzada para generarlos."
    )
    st.stop()


# ============================================================
# INFORMACIÓN GENERAL
# ============================================================

st.divider()
st.markdown("### Información de la evaluación")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Imágenes evaluadas",
    evaluacion["TotalImagenes"],
)

col2.metric(
    "Puestos",
    evaluacion["TotalPuestos"],
)

col3.metric(
    "Particiones",
    evaluacion["NumeroParticiones"],
)

col4.metric(
    "Épocas CNN",
    evaluacion["EpocasCNN"],
)

st.caption(
    f'Última evaluación: {evaluacion["FechaEvaluacion"]}'
)


# ============================================================
# INDICADORES PRINCIPALES
# ============================================================

st.markdown("### Resultados generales")

modelos = evaluacion["Modelos"]

col_cnn, col_regresion = st.columns(2)

with col_cnn:
    st.metric(
        "Accuracy CNN",
        f'{modelos["CNN"]["Promedios"]["Accuracy"]:.2%}',
    )

with col_regresion:
    st.metric(
        "Accuracy Regresión Logística",
        f'{modelos["Regresion_Logistica"]["Promedios"]["Accuracy"]:.2%}',
    )


# ============================================================
# GRÁFICA DE BARRAS POR PARTICIÓN
# ============================================================

st.markdown("### Comparación por partición")

metrica_seleccionada = st.selectbox(
    "Selecciona la métrica",
    METRICAS,
    index=0,
)

datos_particiones = preparar_datos_particiones(
    evaluacion,
    metrica_seleccionada,
)

st.bar_chart(
    datos_particiones,
    x="Partición",
    y=["CNN", "Regresión Logística"],
    x_label="Partición de validación",
    y_label=f"{metrica_seleccionada} (%)",
    stack=False,
    color=["#4D96F5", "#63BF7B"],
    use_container_width=True,
)

st.caption(
    "Cada barra representa el resultado de un modelo "
    "en una partición. Los puestos de validación "
    "no participan en el entrenamiento de esa partición."
)


# ============================================================
# COMPARACIÓN DE MÉTRICAS PROMEDIO
# ============================================================

st.markdown("### Comparación de métricas promedio")

datos_promedios = preparar_promedios(evaluacion)

st.bar_chart(
    datos_promedios,
    x="Métrica",
    y=["CNN", "Regresión Logística"],
    x_label="Métrica",
    y_label="Resultado promedio (%)",
    stack=False,
    color=["#4D96F5", "#63BF7B"],
    use_container_width=True,
)

st.dataframe(
    datos_promedios.style.format({
        "CNN": "{:.2f}%",
        "Regresión Logística": "{:.2f}%",
    }),
    hide_index=True,
    use_container_width=True,
)


# ============================================================
# MATRICES DE CONFUSIÓN
# ============================================================

st.markdown("### Matrices de confusión acumuladas")

col_cnn, col_regresion = st.columns(2)

with col_cnn:
    mostrar_matriz_confusion(
        "CNN",
        modelos["CNN"]["MatrizConfusion"],
    )

with col_regresion:
    mostrar_matriz_confusion(
        "Regresión Logística",
        modelos["Regresion_Logistica"]["MatrizConfusion"],
    )

st.caption(
    "Filas: estados reales. Columnas: estados predichos. "
    "LIBRE = 0 y OCUPADO = 1."
)


# ============================================================
# DETALLE DE PARTICIONES
# ============================================================

with st.expander("Ver detalle de las cinco particiones"):

    for particion in evaluacion["Particiones"]:

        st.markdown(
            f'**Partición {particion["Particion"]}**'
        )

        st.write(
            "Puestos de validación:",
            ", ".join(particion["PuestosValidacion"]),
        )

        st.write(
            f'Entrenamiento: '
            f'{particion["ImagenesEntrenamiento"]} imágenes'
        )

        st.write(
            f'Validación: '
            f'{particion["ImagenesValidacion"]} imágenes'
        )

        filas = []

        for codigo, nombre in NOMBRES_MODELOS.items():

            metricas = particion["Metricas"][codigo]

            filas.append({
                "Modelo": nombre,
                **{
                    metrica: metricas[metrica]
                    for metrica in METRICAS
                },
            })

        tabla = pd.DataFrame(filas)

        st.dataframe(
            tabla.style.format({
                metrica: "{:.2%}"
                for metrica in METRICAS
            }),
            hide_index=True,
            use_container_width=True,
        )

        st.divider()


# ============================================================
# DESCARGAR RESULTADOS
# ============================================================

st.markdown("### Descargar resultados")

st.download_button(
    "⬇️ Descargar evaluación en JSON",
    data=json.dumps(
        evaluacion,
        ensure_ascii=False,
        indent=4,
    ),
    file_name="evaluacion_modelos.json",
    mime="application/json",
    use_container_width=True,
)


# ============================================================
# EVALUACIÓN SOBRE VIDEO INDEPENDIENTE
# ============================================================

mostrar_evaluacion_independiente()
