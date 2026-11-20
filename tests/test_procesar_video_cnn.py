
"""
SMARTPARKING AI
PRUEBAS AUTOMATIZADAS DEL PROCESAMIENTO DE VIDEO CNN

Objetivo:
    Verificar que el procesamiento de videos y las validaciones
    de puestos funcionen correctamente.

Ejecución desde la raíz del proyecto:
    python -m pytest tests/test_procesar_video_cnn.py -v

Importante:
    Estas son pruebas unitarias.
    No procesan videos reales.
    No ejecutan la CNN entrenada.
    No registran información en SQL Server.

Total:
    15 funciones de prueba.
    20 casos de prueba, incluyendo los parametrizados.
"""

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml_pipeline import procesar_video_cnn as modulo


# ============================================================
# SECCIÓN 1. PREPARACIÓN DE DATOS PARA LAS PRUEBAS
# ============================================================
# Estas funciones preparan datos ficticios.
# No son pruebas y pytest no las cuenta como casos ejecutados.


@pytest.fixture
def configuracion_valida():
    """
    Crea una configuración de ejemplo con dos puestos.

    Se reutiliza en las pruebas para evitar repetir
    la misma estructura JSON.
    """
    return {
        "Video": "demo1.mp4",
        "ResolucionOriginal": {
            "Ancho": 1920,
            "Alto": 1080
        },
        "Puestos": [
            {
                "Codigo": "P001",
                "Coordenadas": [
                    [0, 0],
                    [100, 0],
                    [100, 100],
                    [0, 100]
                ]
            },
            {
                "Codigo": "P002",
                "Coordenadas": [
                    [110, 0],
                    [210, 0],
                    [210, 100],
                    [110, 100]
                ]
            }
        ]
    }


def escribir_configuracion(tmp_path, monkeypatch, configuracion):
    """
    Guarda una configuración JSON en una carpeta temporal.

    tmp_path:
        Carpeta temporal creada automáticamente por pytest.

    monkeypatch:
        Permite cambiar temporalmente las rutas utilizadas
        por el módulo sin modificar los archivos originales.
    """
    ruta = tmp_path / "puestos_demo1.json"

    ruta.write_text(
        json.dumps(configuracion),
        encoding="utf-8"
    )

    monkeypatch.setattr(
        modulo,
        "RUTA_PUESTOS",
        ruta
    )

    monkeypatch.setattr(
        modulo,
        "RUTA_VIDEO",
        tmp_path / "demo1.mp4"
    )

    return ruta


def resultado(codigo, estado):
    """
    Simula una predicción de ocupación.

    No utiliza la CNN real.

    Ejemplo:
        P001 -> OCUPADO, confianza 95 %.
    """
    return {
        "Puesto": codigo,
        "Estado": estado,
        "Confianza": 0.95
    }


# ============================================================
# SECCIÓN 2. VALIDACIÓN DE LA CONFIGURACIÓN DEL VIDEO
# ============================================================
# Objetivo:
# Comprobar que el sistema acepte configuraciones correctas
# y rechace configuraciones incorrectas.


def test_cargar_configuracion_valida(
    tmp_path,
    monkeypatch,
    configuracion_valida
):
    """
    PRUEBA 01. Configuración correcta.

    Escenario:
        El JSON contiene dos puestos válidos.

    Resultado esperado:
        El sistema carga correctamente los dos puestos.
    """
    escribir_configuracion(
        tmp_path,
        monkeypatch,
        configuracion_valida
    )

    configuracion = modulo.cargar_configuracion_video()

    assert len(configuracion["Puestos"]) == 2


def test_configuracion_inexistente(tmp_path, monkeypatch):
    """
    PRUEBA 02. Archivo de configuración inexistente.

    Escenario:
        Se intenta cargar un JSON que no existe.

    Resultado esperado:
        El sistema genera FileNotFoundError.
    """
    monkeypatch.setattr(
        modulo,
        "RUTA_PUESTOS",
        tmp_path / "no_existe.json"
    )

    with pytest.raises(
        FileNotFoundError,
        match="No existe la configuración"
    ):
        modulo.cargar_configuracion_video()


def test_configuracion_de_otro_video(
    tmp_path,
    monkeypatch,
    configuracion_valida
):
    """
    PRUEBA 03. Configuración de un video diferente.

    Escenario:
        El JSON corresponde a otro_video.mp4,
        pero se intenta analizar demo1.mp4.

    Resultado esperado:
        El sistema rechaza la configuración.
    """
    configuracion_valida["Video"] = "otro_video.mp4"

    escribir_configuracion(
        tmp_path,
        monkeypatch,
        configuracion_valida
    )

    with pytest.raises(
        ValueError,
        match="La configuración corresponde"
    ):
        modulo.cargar_configuracion_video()


def test_configuracion_sin_puestos(
    tmp_path,
    monkeypatch,
    configuracion_valida
):
    """
    PRUEBA 04. Configuración sin puestos.

    Escenario:
        El JSON contiene una lista de puestos vacía.

    Resultado esperado:
        El sistema informa que no hay puestos configurados.
    """
    configuracion_valida["Puestos"] = []

    escribir_configuracion(
        tmp_path,
        monkeypatch,
        configuracion_valida
    )

    with pytest.raises(
        ValueError,
        match="No hay puestos configurados"
    ):
        modulo.cargar_configuracion_video()


# ============================================================
# SECCIÓN 3. VALIDACIÓN DE PUESTOS Y COORDENADAS
# ============================================================
# Objetivo:
# Evitar errores en los identificadores y polígonos
# utilizados para delimitar los puestos de parqueadero.


def test_codigo_duplicado(
    tmp_path,
    monkeypatch,
    configuracion_valida
):
    """
    PRUEBA 05. Dos puestos con el mismo código.

    Escenario:
        P001 y P002 terminan identificados como P001.

    Resultado esperado:
        El sistema detecta el código duplicado.
    """
    configuracion_valida["Puestos"][1]["Codigo"] = "P001"

    escribir_configuracion(
        tmp_path,
        monkeypatch,
        configuracion_valida
    )

    with pytest.raises(
        ValueError,
        match="Código de puesto duplicado: P001"
    ):
        modulo.cargar_configuracion_video()


@pytest.mark.parametrize(
    "codigo",
    [
        pytest.param("", id="codigo_vacio"),
        pytest.param("   ", id="solo_espacios"),
        pytest.param(None, id="valor_nulo"),
        pytest.param(123, id="codigo_numerico")
    ]
)
def test_codigo_invalido(
    tmp_path,
    monkeypatch,
    configuracion_valida,
    codigo
):
    """
    PRUEBAS 06-09. Códigos inválidos.

    Se ejecuta la misma prueba cuatro veces:

        1. Código vacío.
        2. Código con espacios.
        3. Código nulo.
        4. Código numérico.

    Resultado esperado:
        Los cuatro casos deben ser rechazados.

    Nota:
        No son pruebas repetidas; cada caso representa
        un tipo diferente de dato inválido.
    """
    configuracion_valida["Puestos"][0]["Codigo"] = codigo

    escribir_configuracion(
        tmp_path,
        monkeypatch,
        configuracion_valida
    )

    with pytest.raises(
        ValueError,
        match="Código de puesto vacío o inválido"
    ):
        modulo.cargar_configuracion_video()


@pytest.mark.parametrize(
    "coordenadas",
    [
        pytest.param(
            [],
            id="sin_coordenadas"
        ),
        pytest.param(
            [[0, 0]],
            id="un_solo_punto"
        ),
        pytest.param(
            [
                [0, 0],
                [1, 0],
                [1, 1],
                [0, float("inf")]
            ],
            id="coordenada_infinita"
        )
    ]
)
def test_coordenadas_invalidas(
    tmp_path,
    monkeypatch,
    configuracion_valida,
    coordenadas
):
    """
    PRUEBAS 10-12. Coordenadas inválidas.

    Se verifican tres escenarios:

        1. No existen coordenadas.
        2. Solamente existe un punto.
        3. Una coordenada contiene infinito.

    Resultado esperado:
        El sistema rechaza los polígonos inválidos.
    """
    configuracion_valida["Puestos"][0]["Coordenadas"] = coordenadas

    escribir_configuracion(
        tmp_path,
        monkeypatch,
        configuracion_valida
    )

    with pytest.raises(
        ValueError,
        match="Coordenadas inválidas: P001"
    ):
        modulo.cargar_configuracion_video()


# ============================================================
# SECCIÓN 4. ESTABILIDAD DE LAS PREDICCIONES
# ============================================================
# Objetivo:
# Evitar que una predicción aislada produzca cambios
# incorrectos en el estado de ocupación.
#
# Ejemplo:
# Un vehículo puede quedar parcialmente oculto durante
# un fotograma. No queremos que el puesto cambie
# inmediatamente de OCUPADO a LIBRE.


def test_estabilidad_inicial_y_cambio_confirmado(monkeypatch):
    """
    PRUEBA 13. Confirmación de cambios de estado.

    Configuración:
        Se necesitan dos análisis consecutivos para
        confirmar un cambio de estado.

    Secuencia:
        1. OCUPADO -> estado inicial registrado.
        2. LIBRE   -> posible cambio, todavía pendiente.
        3. LIBRE   -> cambio confirmado.

    Resultado esperado:
        El estado cambia a LIBRE únicamente después
        de recibir la segunda predicción consecutiva.
    """
    monkeypatch.setattr(
        modulo,
        "ESTABILIDAD_ANALISIS",
        2
    )

    estados = {}
    pendientes = {}

    inicial = resultado("P001", "OCUPADO")
    cambio = resultado("P001", "LIBRE")

    # Primer análisis: registra el estado inicial.
    assert modulo.actualizar_estabilidad(
        [inicial],
        estados,
        pendientes
    ) == [inicial]

    # Segundo análisis: detecta un posible cambio.
    assert modulo.actualizar_estabilidad(
        [cambio],
        estados,
        pendientes
    ) == []

    # Todavía debe conservar el estado OCUPADO.
    assert estados["P001"]["Estado"] == "OCUPADO"

    # Tercer análisis: confirma el cambio a LIBRE.
    assert modulo.actualizar_estabilidad(
        [cambio],
        estados,
        pendientes
    ) == [cambio]

    assert estados["P001"]["Estado"] == "LIBRE"


def test_estabilidad_descarta_cambio_no_consecutivo(monkeypatch):
    """
    PRUEBA 14. Descartar un cambio aislado.

    Secuencia:
        1. OCUPADO -> estado inicial.
        2. LIBRE   -> posible cambio.
        3. OCUPADO -> vuelve al estado anterior.

    Resultado esperado:
        No se confirma el cambio a LIBRE porque
        la predicción no fue consecutiva.
    """
    monkeypatch.setattr(
        modulo,
        "ESTABILIDAD_ANALISIS",
        2
    )

    estados = {}
    pendientes = {}

    modulo.actualizar_estabilidad(
        [resultado("P001", "OCUPADO")],
        estados,
        pendientes
    )

    modulo.actualizar_estabilidad(
        [resultado("P001", "LIBRE")],
        estados,
        pendientes
    )

    assert modulo.actualizar_estabilidad(
        [resultado("P001", "OCUPADO")],
        estados,
        pendientes
    ) == []

    # El contador del cambio pendiente debe reiniciarse.
    assert pendientes["P001"]["Cantidad"] == 0

    # El estado confirmado continúa siendo OCUPADO.
    assert estados["P001"]["Estado"] == "OCUPADO"


# ============================================================
# SECCIÓN 5. CONTEO Y VALIDACIÓN DEL PROCESAMIENTO
# ============================================================


def test_contar_estados():
    """
    PRUEBA 15. Contar puestos libres y ocupados.

    Escenario:
        P001 -> LIBRE
        P002 -> OCUPADO
        P003 -> LIBRE

    Resultado esperado:
        2 puestos libres y 1 ocupado.
    """
    estados = {
        "P001": resultado("P001", "LIBRE"),
        "P002": resultado("P002", "OCUPADO"),
        "P003": resultado("P003", "LIBRE")
    }

    assert modulo.contar_estados(estados) == (2, 1)


def test_procesar_video_rechaza_parametro_invalido(monkeypatch):
    """
    PRUEBA 16. Rechazar parámetros incorrectos.

    Escenario:
        Se envía el texto "sí" en un parámetro
        que debe recibir True o False.

    Resultado esperado:
        El sistema genera TypeError.

    Seguridad:
        Se simula el acceso a SQL Server para impedir
        que la prueba cree una ejecución real.
    """
    monkeypatch.setattr(
        modulo,
        "iniciar_ejecucion",
        Mock(
            side_effect=AssertionError(
                "No debe acceder a SQL"
            )
        )
    )

    with pytest.raises(
        TypeError,
        match="estabilizacion_activa"
    ):
        modulo.procesar_video(
            estabilizacion_activa="sí"
        )


def test_procesar_video_inexistente_sin_sql(
    tmp_path,
    monkeypatch
):
    """
    PRUEBA 17. Video inexistente.

    Escenario:
        Se intenta analizar un archivo MP4 inexistente.

    Resultado esperado:
        El sistema genera FileNotFoundError.

    Seguridad:
        Se impide cualquier acceso a SQL Server.
    """
    monkeypatch.setattr(
        modulo,
        "RUTA_VIDEO",
        tmp_path / "video_prueba_inexistente.mp4"
    )

    monkeypatch.setattr(
        modulo,
        "iniciar_ejecucion",
        Mock(
            side_effect=AssertionError(
                "No debe acceder a SQL"
            )
        )
    )

    with pytest.raises(
        FileNotFoundError,
        match="No existe el video"
    ):
        modulo.procesar_video(
            estabilizacion_activa=False
        )


# ============================================================
# SECCIÓN 6. CONVERSIÓN DE VIDEO A FORMATO H.264
# ============================================================
# Objetivo:
# Comprobar que el sistema maneje correctamente
# las conversiones de video realizadas mediante FFmpeg.
#
# FFmpeg se simula: no se convierten videos reales.


def test_conversion_h264_sin_ffmpeg(tmp_path, monkeypatch):
    """
    PRUEBA 18. FFmpeg no está instalado.

    Escenario:
        El sistema no encuentra el ejecutable FFmpeg.

    Resultado esperado:
        Se genera RuntimeError con un mensaje claro.
    """
    monkeypatch.setattr(
        modulo.shutil,
        "which",
        lambda nombre: None
    )

    with pytest.raises(
        RuntimeError,
        match="FFmpeg no está disponible"
    ):
        modulo.convertir_video_h264(
            tmp_path / "origen.mp4",
            tmp_path / "final.mp4"
        )


def test_conversion_fallida_conserva_video_anterior(
    tmp_path,
    monkeypatch
):
    """
    PRUEBA 19. Error durante la conversión.

    Escenario:
        Ya existe un video final válido.
        Se intenta generar uno nuevo, pero FFmpeg falla.

    Resultado esperado:
        1. Se informa el error.
        2. El video anterior se conserva.
        3. No queda un archivo temporal de conversión.
    """
    origen = tmp_path / "temporal.mp4"
    destino = tmp_path / "final.mp4"

    destino.write_bytes(
        b"video anterior valido"
    )

    monkeypatch.setattr(
        modulo.shutil,
        "which",
        lambda nombre: "ffmpeg-simulado"
    )

    def fallo(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1,
            args[0],
            stderr="fallo simulado"
        )

    monkeypatch.setattr(
        modulo.subprocess,
        "run",
        fallo
    )

    with pytest.raises(
        RuntimeError,
        match="Error durante la conversión H.264"
    ):
        modulo.convertir_video_h264(
            origen,
            destino
        )

    # El archivo original no debe perderse.
    assert destino.read_bytes() == b"video anterior valido"

    # No deben quedar archivos temporales.
    assert not (
        tmp_path / "final_conversion.mp4"
    ).exists()


def test_conversion_exitosa_reemplaza_video(
    tmp_path,
    monkeypatch
):
    """
    PRUEBA 20. Conversión exitosa.

    Escenario:
        Existe un video anterior.
        FFmpeg genera correctamente un video nuevo.

    Resultado esperado:
        1. Se reemplaza el archivo anterior.
        2. El contenido corresponde al nuevo video.
        3. No quedan archivos temporales.
    """
    origen = tmp_path / "temporal.mp4"
    destino = tmp_path / "final.mp4"

    destino.write_bytes(
        b"video anterior"
    )

    monkeypatch.setattr(
        modulo.shutil,
        "which",
        lambda nombre: "ffmpeg-simulado"
    )

    def conversion_simulada(comando, **kwargs):
        Path(comando[-1]).write_bytes(
            b"video nuevo"
        )

        return subprocess.CompletedProcess(
            comando,
            0
        )

    monkeypatch.setattr(
        modulo.subprocess,
        "run",
        conversion_simulada
    )

    assert modulo.convertir_video_h264(
        origen,
        destino
    ) == str(destino)

    # Verifica que el nuevo archivo reemplazó al anterior.
    assert destino.read_bytes() == b"video nuevo"

    # Verifica la limpieza del archivo temporal.
    assert not (
        tmp_path / "final_conversion.mp4"
    ).exists()
