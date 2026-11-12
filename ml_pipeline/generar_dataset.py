"""SmartParking AI: ampliación incremental y segura del dataset de puestos.

Conserva imágenes y etiquetas existentes. Añade solo muestras faltantes.
No reescribe el CSV si falla la extracción o validación.
"""
import csv
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
RUTA_VIDEO = RAIZ / 'datalake' / 'videos' / 'demo.mp4'
RUTA_JSON = RAIZ / 'datalake' / 'resultados' / 'puestos_demo.json'
RUTA_DATASET = RAIZ / 'datalake' / 'dataset'
RUTA_IMAGENES = RUTA_DATASET / 'imagenes'
RUTA_CSV = RUTA_DATASET / 'etiquetas.csv'
NUM_MOMENTOS = 5
CAMPOS = ['Archivo', 'Puesto', 'Momento', 'Fotograma', 'TiempoSegundos', 'Etiqueta']


def cargar_puestos():
    if not RUTA_JSON.is_file():
        raise FileNotFoundError(f'No existe: {RUTA_JSON}')
    configuracion = json.loads(RUTA_JSON.read_text(encoding='utf-8'))
    puestos = configuracion['Puestos']
    codigos = [p['Codigo'] for p in puestos]
    if not puestos or len(codigos) != len(set(codigos)):
        raise ValueError('No hay puestos o existen códigos repetidos.')
    for puesto in puestos:
        puntos = puesto['Coordenadas']
        if len(puntos) != 4 or any(len(p) != 2 for p in puntos):
            raise ValueError(f'Coordenadas incorrectas en {puesto["Codigo"]}.')
    return configuracion


def obtener_momentos(total_fotogramas):
    if total_fotogramas <= 0:
        raise ValueError('El video no contiene fotogramas.')
    return np.linspace(0, total_fotogramas - 1,
                       min(NUM_MOMENTOS, total_fotogramas), dtype=int).tolist()


def recortar_puesto(fotograma, coordenadas):
    alto, ancho = fotograma.shape[:2]
    puntos = np.array(coordenadas, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(puntos)
    x1, y1, x2, y2 = max(0, x), max(0, y), min(ancho, x + w), min(alto, y + h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Coordenadas fuera del fotograma.')
    return fotograma[y1:y2, x1:x2]


def cargar_registros():
    if not RUTA_CSV.exists():
        return [], {}
    with RUTA_CSV.open('r', newline='', encoding='utf-8-sig') as archivo:
        lector = csv.DictReader(archivo)
        if lector.fieldnames is None or any(c not in lector.fieldnames for c in CAMPOS):
            raise ValueError('El CSV existente no tiene las columnas esperadas.')
        registros = list(lector)
    por_archivo = {}
    for registro in registros:
        nombre = registro['Archivo']
        if nombre in por_archivo:
            raise ValueError(f'Archivo duplicado en CSV: {nombre}')
        por_archivo[nombre] = registro
    return registros, por_archivo


def guardar_csv_atomico(registros):
    RUTA_DATASET.mkdir(parents=True, exist_ok=True)
    temporal = None
    try:
        with tempfile.NamedTemporaryFile('w', newline='', encoding='utf-8-sig',
                                         dir=RUTA_DATASET, prefix='etiquetas_',
                                         suffix='.tmp', delete=False) as archivo:
            temporal = Path(archivo.name)
            escritor = csv.DictWriter(archivo, fieldnames=CAMPOS)
            escritor.writeheader()
            escritor.writerows(registros)
        os.replace(temporal, RUTA_CSV)
    finally:
        if temporal is not None and temporal.exists():
            temporal.unlink()


def generar_dataset():
    configuracion = cargar_puestos()
    puestos = configuracion['Puestos']
    if not RUTA_VIDEO.is_file():
        raise FileNotFoundError(f'No existe: {RUTA_VIDEO}')
    existentes, indice = cargar_registros()
    video = cv2.VideoCapture(str(RUTA_VIDEO))
    if not video.isOpened():
        video.release()
        raise RuntimeError('No se pudo abrir el video.')

    nuevos = []
    imagenes_creadas = []
    try:
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(video.get(cv2.CAP_PROP_FPS))
        ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0:
            raise ValueError('FPS inválidos.')
        resolucion = configuracion['ResolucionOriginal']
        if (ancho, alto) != (resolucion['Ancho'], resolucion['Alto']):
            raise ValueError('La resolución del video no coincide con la configuración.')
        momentos = obtener_momentos(total)
        esperados = []
        for indice_momento, numero in enumerate(momentos, 1):
            for puesto in puestos:
                nombre = f'{puesto["Codigo"]}_M{indice_momento:02d}_F{numero:06d}.jpg'
                esperados.append((nombre, puesto, indice_momento, numero))

        # No continuar si hay muestras registradas que no pertenecen a esta configuración.
        nombres_esperados = {nombre for nombre, _, _, _ in esperados}
        ajenos = set(indice) - nombres_esperados
        if ajenos:
            raise ValueError('El CSV contiene archivos ajenos a la configuración actual: '
                             + ', '.join(sorted(ajenos)[:5]))
        # Evitar que imágenes antiguas desaparecidas sean regeneradas silenciosamente.
        faltantes_existentes = [n for n in indice if not (RUTA_IMAGENES / n).is_file()]
        if faltantes_existentes:
            raise FileNotFoundError('Hay imágenes etiquetadas que faltan: '
                                    + ', '.join(faltantes_existentes[:5]))

        pendientes = [(n, p, m, f) for n, p, m, f in esperados if n not in indice]
        conflictos = [n for n, _, _, _ in pendientes if (RUTA_IMAGENES / n).exists()]
        if conflictos:
            raise FileExistsError('Hay imágenes sin registro CSV; revisar antes de continuar: '
                                  + ', '.join(conflictos[:5]))
        RUTA_IMAGENES.mkdir(parents=True, exist_ok=True)
        print('\nSMARTPARKING AI - GENERACIÓN INCREMENTAL')
        print(f'Puestos: {len(puestos)} | Momentos: {len(momentos)}')
        print(f'Registros existentes: {len(existentes)} | Nuevos por generar: {len(pendientes)}')
        if not pendientes:
            print('No hay imágenes nuevas. Etiquetas existentes conservadas.')
            return existentes

        por_fotograma = {}
        for nombre, puesto, momento, numero in pendientes:
            por_fotograma.setdefault(numero, []).append((nombre, puesto, momento))
        for numero, elementos in por_fotograma.items():
            video.set(cv2.CAP_PROP_POS_FRAMES, numero)
            correcto, fotograma = video.read()
            if not correcto:
                raise RuntimeError(f'No se pudo leer el fotograma {numero}.')
            for nombre, puesto, momento in elementos:
                recorte = recortar_puesto(fotograma, puesto['Coordenadas'])
                destino = RUTA_IMAGENES / nombre
                if not cv2.imwrite(str(destino), recorte):
                    raise IOError(f'No se pudo guardar {nombre}')
                imagenes_creadas.append(destino)
                nuevos.append({
                    'Archivo': nombre,
                    'Puesto': puesto['Codigo'],
                    'Momento': momento,
                    'Fotograma': numero,
                    'TiempoSegundos': round(numero / fps, 2),
                    'Etiqueta': '',
                })
                print(f'  {puesto["Codigo"]}: {nombre}')
        # Sólo modificar el CSV una vez completadas todas las imágenes.
        resultado = existentes + nuevos
        guardar_csv_atomico(resultado)
        print(f'\nImágenes nuevas: {len(nuevos)}')
        print(f'Total de registros: {len(resultado)}')
        print(f'CSV: {RUTA_CSV}')
        return resultado
    except Exception:
        # Limpiar solamente imágenes generadas por esta ejecución.
        for ruta in imagenes_creadas:
            ruta.unlink(missing_ok=True)
        raise
    finally:
        video.release()


if __name__ == '__main__':
    generar_dataset()
