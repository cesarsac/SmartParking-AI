
"""
SmartParking AI
Archivo: ml_pipeline/interfaz_ocupacion_actual.py

Consulta y visualización de la ocupación actual mediante FastAPI.

Funcionalidades:
- Consultar los estados de los puestos desde FastAPI.
- Mostrar indicadores de ocupación.
- Representar gráficamente los puestos.
- Mostrar el detalle de cada puesto.
- Manejar errores de conexión y tiempos de espera.
- Registrar errores técnicos en los logs de Streamlit.
- Conservar la última consulta exitosa.
- Permitir actualizar manualmente la información.
"""

# ============================================================
# IMPORTACIONES
# ============================================================

from datetime import datetime
from io import BytesIO
import logging
import os

import pandas as pd
import requests
import streamlit as st

from PIL import Image, ImageDraw


# ============================================================
# CONFIGURACIÓN DE FASTAPI
# ============================================================

URL_API = os.getenv(
    "SMARTPARKING_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

ENDPOINT_OCUPACION = f"{URL_API}/api/ocupacion/actual"

# Tiempo máximo de espera en segundos.
TIMEOUT_API = 12

# Logger del módulo.
logger = logging.getLogger(__name__)


# ============================================================
# FUNCIÓN 1: CONSULTAR OCUPACIÓN ACTUAL
# ============================================================

def consultar_ocupacion_actual() -> dict:
    """
    Consulta los estados actuales de los puestos mediante FastAPI.

    No modifica información de SQL Server.

    Retorna:
        dict: Respuesta de ocupación.

    Excepciones:
        requests.RequestException: Problemas de comunicación.
        ValueError: Respuesta inválida.
    """

    respuesta = requests.get(
        ENDPOINT_OCUPACION,
        timeout=TIMEOUT_API
    )

    respuesta.raise_for_status()

    datos = respuesta.json()

    if (
        not isinstance(datos, dict)
        or not isinstance(datos.get("puestos"), list)
    ):
        raise ValueError(
            "La API no devolvió una lista válida de puestos."
        )

    return datos


# ============================================================
# FUNCIÓN 2: DIBUJAR UN PUESTO
# ============================================================

def dibujo_puesto(codigo: str, estado: str) -> bytes:
    """
    Genera una imagen PNG del puesto en memoria.

    Estados:
        LIBRE: Espacio vacío.
        OCUPADO: Vehículo rojo.
        DESCONOCIDO: Signo de interrogación.
    """

    estado = str(
        estado or "DESCONOCIDO"
    ).upper().strip()

    escala = 3

    ancho, alto = 180, 168

    colores = {
        "OCUPADO": (255, 242, 242),
        "LIBRE": (236, 250, 242),
        "DESCONOCIDO": (243, 245, 247),
    }

    fondo = colores.get(
        estado,
        colores["DESCONOCIDO"]
    )

    borde = {
        "OCUPADO": (208, 57, 69),
        "LIBRE": (46, 160, 98),
        "DESCONOCIDO": (150, 159, 172),
    }.get(
        estado,
        (150, 159, 172)
    )

    imagen = Image.new(
        "RGB",
        (ancho * escala, alto * escala),
        "white"
    )

    lapiz = ImageDraw.Draw(imagen)

    def rect(caja, **kwargs):
        """Dibuja rectángulos redondeados a escala."""

        lapiz.rounded_rectangle(
            tuple(int(v * escala) for v in caja),
            **{
                **kwargs,
                "radius": int(
                    kwargs.get("radius", 0) * escala
                ),
                "width": int(
                    kwargs.get("width", 1) * escala
                ),
            }
        )

    # Delimitación del puesto.
    rect(
        (32, 8, 148, 160),
        radius=9,
        fill=fondo,
        outline=borde,
        width=3
    )

    lapiz.line(
        [
            (45 * escala, 145 * escala),
            (45 * escala, 23 * escala)
        ],
        fill=borde,
        width=2 * escala
    )

    lapiz.line(
        [
            (135 * escala, 145 * escala),
            (135 * escala, 23 * escala)
        ],
        fill=borde,
        width=2 * escala
    )

    # ========================================================
    # PUESTO OCUPADO
    # ========================================================

    if estado == "OCUPADO":

        # Ruedas del vehículo.
        for x1, y1, x2, y2 in [
            (61, 42, 70, 68),
            (110, 42, 119, 68),
            (61, 103, 70, 128),
            (110, 103, 119, 128),
        ]:

            rect(
                (x1, y1, x2, y2),
                radius=3,
                fill="#30343C"
            )

        # Carrocería roja.
        rect(
            (67, 25, 113, 143),
            radius=15,
            fill="#D32F40",
            outline="#8E1E2C",
            width=2
        )

        # Parabrisas.
        rect(
            (72, 46, 108, 70),
            radius=6,
            fill="#A9D7EA",
            outline="#6F9EB2",
            width=1
        )

        # Vidrio trasero.
        rect(
            (72, 108, 108, 127),
            radius=5,
            fill="#A9D7EA",
            outline="#6F9EB2",
            width=1
        )

        # Luces.
        rect(
            (75, 30, 84, 35),
            radius=2,
            fill="#FFE3A3"
        )

        rect(
            (96, 30, 105, 35),
            radius=2,
            fill="#FFE3A3"
        )

        lapiz.line(
            [
                (77 * escala, 84 * escala),
                (103 * escala, 84 * escala)
            ],
            fill="#A91F30",
            width=2 * escala
        )

    # ========================================================
    # PUESTO DESCONOCIDO
    # ========================================================

    elif estado != "LIBRE":

        lapiz.arc(
            (
                77 * escala,
                54 * escala,
                103 * escala,
                87 * escala
            ),
            190,
            530,
            fill=borde,
            width=5 * escala
        )

        lapiz.line(
            [
                (90 * escala, 86 * escala),
                (90 * escala, 100 * escala)
            ],
            fill=borde,
            width=5 * escala
        )

        lapiz.ellipse(
            (
                87 * escala,
                109 * escala,
                93 * escala,
                115 * escala
            ),
            fill=borde
        )

    # Reducir imagen para mejorar los bordes.
    imagen = imagen.resize(
        (ancho, alto),
        Image.Resampling.LANCZOS
    )

    salida = BytesIO()

    imagen.save(
        salida,
        format="PNG"
    )

    return salida.getvalue()


# ============================================================
# FUNCIÓN 3: MOSTRAR CUADRÍCULA DE PUESTOS
# ============================================================

def mostrar_cuadricula(puestos: list[dict]) -> None:
    """
    Muestra los puestos organizados en filas de cinco columnas.
    """

    if not puestos:
        st.info("No hay puestos para mostrar.")
        return

    puestos_ordenados = sorted(
        puestos,
        key=lambda p: str(p.get("Codigo", ""))
    )

    for inicio in range(
        0,
        len(puestos_ordenados),
        5
    ):

        columnas = st.columns(
            5,
            gap="small"
        )

        for columna, puesto in zip(
            columnas,
            puestos_ordenados[inicio:inicio + 5]
        ):

            codigo = str(
                puesto.get(
                    "Codigo",
                    "SIN CÓDIGO"
                )
            )

            estado = str(
                puesto.get("EstadoActual")
                or "DESCONOCIDO"
            ).upper().strip()

            if estado not in (
                "LIBRE",
                "OCUPADO"
            ):
                estado = "DESCONOCIDO"

            color = {
                "LIBRE": "green",
                "OCUPADO": "red",
                "DESCONOCIDO": "gray"
            }[estado]

            with columna:

                with st.container(border=True):

                    st.markdown(
                        f"**{codigo}**"
                    )

                    st.image(
                        dibujo_puesto(
                            codigo,
                            estado
                        ),
                        width=150
                    )

                    st.markdown(
                        f":{color}[**{estado}**]"
                    )


# ============================================================
# FUNCIÓN 4: MOSTRAR DETALLE DE PUESTOS
# ============================================================

def mostrar_detalle(puestos: list[dict]) -> None:
    """
    Muestra la información detallada de los puestos.

    La tabla es únicamente de consulta.
    """

    if not puestos:
        return

    filas = []

    for puesto in puestos:

        filas.append({
            "Código": puesto.get("Codigo"),
            "Estado": puesto.get("EstadoActual"),
            "Parqueadero ID": puesto.get("ParqueaderoID"),
            "Cámara ID": puesto.get("CamaraID"),
            "Última actualización": puesto.get(
                "FechaActualizacion"
            ),
        })

    st.dataframe(
        pd.DataFrame(filas),
        width="stretch",
        hide_index=True,
        height=min(
            650,
            38 * (len(filas) + 1) + 10
        ),
    )


# ============================================================
# FUNCIÓN 5: PANTALLA PRINCIPAL DE OCUPACIÓN
# ============================================================

def mostrar_pantalla() -> None:
    """
    Presenta la ocupación actual.

    Características:
    - Primera consulta automática.
    - Actualización manual.
    - Manejo de errores de conexión.
    - Control de tiempo de espera.
    - Registro de errores técnicos.
    - Conservación de la última consulta exitosa.
    """

    st.title(
        "🚗 Ocupación actual del parqueadero"
    )

    st.caption(
        "Estados registrados en SmartParkingDB "
        "y consultados mediante FastAPI."
    )

    # ========================================================
    # INICIALIZAR ESTADO DE SESIÓN
    # ========================================================

    if "ocupacion_actual_datos" not in st.session_state:
        st.session_state.ocupacion_actual_datos = None

    if "ocupacion_actual_consulta" not in st.session_state:
        st.session_state.ocupacion_actual_consulta = None

    if "ocupacion_actual_intentada" not in st.session_state:
        st.session_state.ocupacion_actual_intentada = False

    # ========================================================
    # BOTÓN DE ACTUALIZACIÓN
    # ========================================================

    actualizar = st.button(
        "🔄 Actualizar ocupación",
        type="primary"
    )

    # Consultar automáticamente una sola vez.
    # Después, únicamente mediante el botón.

    if (
        actualizar
        or not st.session_state.ocupacion_actual_intentada
    ):

        st.session_state.ocupacion_actual_intentada = True

        try:

            with st.spinner(
                "Consultando la ocupación actual..."
            ):

                datos = consultar_ocupacion_actual()

            # Actualizar datos solamente si la consulta fue exitosa.
            st.session_state.ocupacion_actual_datos = datos

            st.session_state.ocupacion_actual_consulta = (
                datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            )

            if actualizar:
                st.success(
                    "Información actualizada correctamente."
                )

        # ====================================================
        # ERROR: TIEMPO DE ESPERA
        # ====================================================

        except requests.Timeout:

            logger.exception(
                "Tiempo de espera agotado al consultar ocupación"
            )

            st.warning(
                "El servicio está tardando demasiado en responder. "
                "Intenta actualizar nuevamente."
            )

        # ====================================================
        # ERROR: CONEXIÓN CON FASTAPI
        # ====================================================

        except requests.ConnectionError:

            logger.exception(
                "No fue posible conectar con FastAPI"
            )

            st.error(
                "El servicio de SmartParking AI no está "
                "disponible temporalmente. "
                "Comprueba que FastAPI esté funcionando "
                "e intenta actualizar nuevamente."
            )

        # ====================================================
        # ERROR: RESPUESTA HTTP
        # ====================================================

        except requests.HTTPError:

            logger.exception(
                "FastAPI devolvió un error HTTP"
            )

            st.error(
                "El servicio presentó un problema "
                "al consultar la ocupación. "
                "Intenta nuevamente."
            )

        # ====================================================
        # ERROR: COMUNICACIÓN GENERAL
        # ====================================================

        except requests.RequestException:

            logger.exception(
                "Error de comunicación con FastAPI"
            )

            st.error(
                "No fue posible completar la consulta "
                "de ocupación. Intenta nuevamente."
            )

        # ====================================================
        # ERROR: RESPUESTA INVÁLIDA
        # ====================================================

        except (ValueError, TypeError):

            logger.exception(
                "Respuesta de ocupación inválida"
            )

            st.error(
                "El servicio devolvió información "
                "que no se pudo interpretar."
            )

    # ========================================================
    # RECUPERAR ÚLTIMA CONSULTA EXITOSA
    # ========================================================

    datos = st.session_state.ocupacion_actual_datos

    if datos is None:

        st.info(
            "No hay información de ocupación disponible. "
            "Pulsa 'Actualizar ocupación' para volver a consultar."
        )

        return

    st.caption(
        "Última consulta exitosa: "
        f"{st.session_state.ocupacion_actual_consulta}"
    )

    # ========================================================
    # CALCULAR INDICADORES
    # ========================================================

    puestos = datos["puestos"]

    total = len(puestos)

    libres = sum(
        str(
            p.get("EstadoActual", "")
        ).upper() == "LIBRE"
        for p in puestos
    )

    ocupados = sum(
        str(
            p.get("EstadoActual", "")
        ).upper() == "OCUPADO"
        for p in puestos
    )

    desconocidos = (
        total - libres - ocupados
    )

    porcentaje = (
        ocupados / total * 100
        if total
        else 0.0
    )

    # ========================================================
    # MOSTRAR INDICADORES
    # ========================================================

    st.subheader(
        "Resumen general"
    )

    indicadores = st.columns(
        5,
        gap="small"
    )

    indicadores[0].metric(
        "Total de puestos",
        total
    )

    indicadores[1].metric(
        "Libres",
        libres
    )

    indicadores[2].metric(
        "Ocupados",
        ocupados
    )

    indicadores[3].metric(
        "Desconocidos",
        desconocidos
    )

    indicadores[4].metric(
        "Ocupación",
        f"{porcentaje:.1f}%"
    )

    # ========================================================
    # MOSTRAR CUADRÍCULA
    # ========================================================

    st.divider()

    st.subheader(
        "Estado de los puestos"
    )

    mostrar_cuadricula(
        puestos
    )

    st.caption(
        "🔴 Vehículo rojo: ocupado  ·  "
        "🟢 Espacio vacío: libre  ·  "
        "⚪ ?: desconocido"
    )

    # ========================================================
    # MOSTRAR DETALLE
    # ========================================================

    st.divider()

    st.subheader(
        "Detalle de los puestos"
    )

    mostrar_detalle(
        puestos
    )


# ============================================================
# EJECUCIÓN DE LA PANTALLA
# ============================================================

mostrar_pantalla()
