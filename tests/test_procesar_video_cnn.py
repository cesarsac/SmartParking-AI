"""Pruebas unitarias seguras del procesamiento CNN de SmartParking AI.

Ejecutar desde la raíz: python -m pytest tests/test_procesar_video_cnn.py -v
No procesa videos reales, no usa el modelo CNN ni escribe en SQL Server.
"""
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml_pipeline import procesar_video_cnn as modulo


@pytest.fixture
def configuracion_valida():
    return {
        "Video": "demo1.mp4",
        "ResolucionOriginal": {"Ancho": 1920, "Alto": 1080},
        "Puestos": [
            {"Codigo": "P001", "Coordenadas": [[0, 0], [100, 0], [100, 100], [0, 100]]},
            {"Codigo": "P002", "Coordenadas": [[110, 0], [210, 0], [210, 100], [110, 100]]},
        ],
    }


def escribir_configuracion(tmp_path, monkeypatch, configuracion):
    ruta = tmp_path / "puestos_demo1.json"
    ruta.write_text(json.dumps(configuracion), encoding="utf-8")
    monkeypatch.setattr(modulo, "RUTA_PUESTOS", ruta)
    monkeypatch.setattr(modulo, "RUTA_VIDEO", tmp_path / "demo1.mp4")
    return ruta


def resultado(codigo, estado):
    return {"Puesto": codigo, "Estado": estado, "Confianza": 0.95}


def test_cargar_configuracion_valida(tmp_path, monkeypatch, configuracion_valida):
    escribir_configuracion(tmp_path, monkeypatch, configuracion_valida)
    assert len(modulo.cargar_configuracion_video()["Puestos"]) == 2


def test_configuracion_inexistente(tmp_path, monkeypatch):
    monkeypatch.setattr(modulo, "RUTA_PUESTOS", tmp_path / "no_existe.json")
    with pytest.raises(FileNotFoundError, match="No existe la configuración"):
        modulo.cargar_configuracion_video()


def test_configuracion_de_otro_video(tmp_path, monkeypatch, configuracion_valida):
    configuracion_valida["Video"] = "otro_video.mp4"
    escribir_configuracion(tmp_path, monkeypatch, configuracion_valida)
    with pytest.raises(ValueError, match="La configuración corresponde"):
        modulo.cargar_configuracion_video()


def test_configuracion_sin_puestos(tmp_path, monkeypatch, configuracion_valida):
    configuracion_valida["Puestos"] = []
    escribir_configuracion(tmp_path, monkeypatch, configuracion_valida)
    with pytest.raises(ValueError, match="No hay puestos configurados"):
        modulo.cargar_configuracion_video()


def test_codigo_duplicado(tmp_path, monkeypatch, configuracion_valida):
    configuracion_valida["Puestos"][1]["Codigo"] = "P001"
    escribir_configuracion(tmp_path, monkeypatch, configuracion_valida)
    with pytest.raises(ValueError, match="Código de puesto duplicado: P001"):
        modulo.cargar_configuracion_video()


@pytest.mark.parametrize("codigo", ["", "   ", None, 123])
def test_codigo_invalido(tmp_path, monkeypatch, configuracion_valida, codigo):
    configuracion_valida["Puestos"][0]["Codigo"] = codigo
    escribir_configuracion(tmp_path, monkeypatch, configuracion_valida)
    with pytest.raises(ValueError, match="Código de puesto vacío o inválido"):
        modulo.cargar_configuracion_video()


@pytest.mark.parametrize("coordenadas", [[], [[0, 0]], [[0, 0], [1, 0], [1, 1], [0, float('inf')]]])
def test_coordenadas_invalidas(tmp_path, monkeypatch, configuracion_valida, coordenadas):
    configuracion_valida["Puestos"][0]["Coordenadas"] = coordenadas
    escribir_configuracion(tmp_path, monkeypatch, configuracion_valida)
    with pytest.raises(ValueError, match="Coordenadas inválidas: P001"):
        modulo.cargar_configuracion_video()


def test_estabilidad_inicial_y_cambio_confirmado(monkeypatch):
    monkeypatch.setattr(modulo, "ESTABILIDAD_ANALISIS", 2)
    estados, pendientes = {}, {}
    inicial = resultado("P001", "OCUPADO")
    cambio = resultado("P001", "LIBRE")
    assert modulo.actualizar_estabilidad([inicial], estados, pendientes) == [inicial]
    assert modulo.actualizar_estabilidad([cambio], estados, pendientes) == []
    assert estados["P001"]["Estado"] == "OCUPADO"
    assert modulo.actualizar_estabilidad([cambio], estados, pendientes) == [cambio]
    assert estados["P001"]["Estado"] == "LIBRE"


def test_estabilidad_descarta_cambio_no_consecutivo(monkeypatch):
    monkeypatch.setattr(modulo, "ESTABILIDAD_ANALISIS", 2)
    estados, pendientes = {}, {}
    modulo.actualizar_estabilidad([resultado("P001", "OCUPADO")], estados, pendientes)
    modulo.actualizar_estabilidad([resultado("P001", "LIBRE")], estados, pendientes)
    assert modulo.actualizar_estabilidad([resultado("P001", "OCUPADO")], estados, pendientes) == []
    assert pendientes["P001"]["Cantidad"] == 0
    assert estados["P001"]["Estado"] == "OCUPADO"


def test_contar_estados():
    estados = {
        "P001": resultado("P001", "LIBRE"),
        "P002": resultado("P002", "OCUPADO"),
        "P003": resultado("P003", "LIBRE"),
    }
    assert modulo.contar_estados(estados) == (2, 1)


def test_procesar_video_rechaza_parametro_invalido(monkeypatch):
    monkeypatch.setattr(modulo, "iniciar_ejecucion", Mock(side_effect=AssertionError("No debe acceder a SQL")))
    with pytest.raises(TypeError, match="estabilizacion_activa"):
        modulo.procesar_video(estabilizacion_activa="sí")


def test_procesar_video_inexistente_sin_sql(tmp_path, monkeypatch):
    monkeypatch.setattr(modulo, "RUTA_VIDEO", tmp_path / "video_prueba_inexistente.mp4")
    monkeypatch.setattr(modulo, "iniciar_ejecucion", Mock(side_effect=AssertionError("No debe acceder a SQL")))
    with pytest.raises(FileNotFoundError, match="No existe el video"):
        modulo.procesar_video(estabilizacion_activa=False)


def test_conversion_h264_sin_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(modulo.shutil, "which", lambda nombre: None)
    with pytest.raises(RuntimeError, match="FFmpeg no está disponible"):
        modulo.convertir_video_h264(tmp_path / "origen.mp4", tmp_path / "final.mp4")


def test_conversion_fallida_conserva_video_anterior(tmp_path, monkeypatch):
    origen = tmp_path / "temporal.mp4"
    destino = tmp_path / "final.mp4"
    destino.write_bytes(b"video anterior valido")
    monkeypatch.setattr(modulo.shutil, "which", lambda nombre: "ffmpeg-simulado")

    def fallo(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr="fallo simulado")

    monkeypatch.setattr(modulo.subprocess, "run", fallo)
    with pytest.raises(RuntimeError, match="Error durante la conversión H.264"):
        modulo.convertir_video_h264(origen, destino)
    assert destino.read_bytes() == b"video anterior valido"
    assert not (tmp_path / "final_conversion.mp4").exists()


def test_conversion_exitosa_reemplaza_video(tmp_path, monkeypatch):
    origen = tmp_path / "temporal.mp4"
    destino = tmp_path / "final.mp4"
    destino.write_bytes(b"video anterior")
    monkeypatch.setattr(modulo.shutil, "which", lambda nombre: "ffmpeg-simulado")

    def conversion_simulada(comando, **kwargs):
        Path(comando[-1]).write_bytes(b"video nuevo")
        return subprocess.CompletedProcess(comando, 0)

    monkeypatch.setattr(modulo.subprocess, "run", conversion_simulada)
    assert modulo.convertir_video_h264(origen, destino) == str(destino)
    assert destino.read_bytes() == b"video nuevo"
    assert not (tmp_path / "final_conversion.mp4").exists()
