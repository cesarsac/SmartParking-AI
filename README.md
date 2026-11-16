# SmartParking AI

Sistema de análisis de ocupación de puestos de parqueadero mediante visión por computador y una red neuronal convolucional (CNN).

## Descripción

SmartParking AI analiza imágenes de puestos delimitados en un video, clasifica cada puesto como **LIBRE** u **OCUPADO** y permite consultar resultados e historial desde una interfaz web. El proyecto integra una CNN desarrollada con PyTorch, una API REST con FastAPI, una interfaz Streamlit y SQL Server.

El proyecto se ha desarrollado para fines académicos y de demostración. Los resultados de las pruebas no garantizan el mismo desempeño en cualquier cámara, iluminación o parqueadero.

## Arquitectura

```mermaid
flowchart LR
    U[Usuario] --> S[Streamlit]
    S --> A[FastAPI]
    A --> M[CNN PyTorch]
    A --> DB[(SQL Server)]
    S --> D[Videos y datasets locales]
```

Docker Compose define tres servicios: `sqlserver`, `backend` y `frontend`.

| Servicio | Tecnología | Acceso desde el equipo local |
|---|---|---|
| `sqlserver` | SQL Server 2022 | `127.0.0.1:1433` |
| `backend` | FastAPI / Uvicorn | `http://127.0.0.1:8000` |
| `frontend` | Streamlit | `http://127.0.0.1:8501` |

Los puertos anteriores corresponden a la configuración local del archivo `docker-compose.yml`.

## Tecnologías

- Python 3.11, PyTorch y NumPy para clasificación de imágenes.
- OpenCV para extracción de fotogramas y procesamiento de video.
- Streamlit para la interfaz web.
- FastAPI para servicios REST.
- SQL Server 2022 y ODBC Driver 18 para persistencia.
- Docker y Docker Compose para despliegue local.

## Estructura del repositorio

```text
SmartParking-AI/
├── .env.example
├── .streamlit/config.toml
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── api/
│   │   ├── api_estado_sistema.py
│   │   ├── api_predecir_ocupacion.py
│   │   ├── api_ocupacion_actual.py
│   │   ├── api_consultar_puestos.py
│   │   ├── api_consultar_detecciones.py
│   │   ├── api_consultar_ejecuciones.py
│   │   ├── api_consultar_modelos.py
│   │   ├── api_registrar_analisis_cnn.py
│   │   ├── api_gestion_puestos.py
│   │   ├── api_gestion_camaras.py
│   │   └── api_gestion_parqueaderos.py
│   └── base_datos/
│       ├── conexion_sqlserver.py
│       └── registrar_detecciones_sqlserver.py
├── database/
│   ├── 01_create_database.sql
│   ├── 02_create_tables.sql
│   ├── 03_seed_data.sql
│   └── 04_verificar_estructura_camaras.sql
├── ml_pipeline/
│   ├── Dockerfile
│   ├── interfaz_smartparking.py
│   ├── configurar_puestos.py
│   ├── generar_dataset.py
│   ├── generar_dataset_evaluacion.py
│   ├── etiquetar_puestos.py
│   ├── entrenar_cnn.py
│   ├── entrenar_regresion_logistica.py
│   ├── evaluar_modelos.py
│   ├── evaluar_video_independiente.py
│   ├── validacion_cruzada_modelos.py
│   ├── procesar_video_cnn.py
│   ├── sincronizar_puestos_sqlserver.py
│   ├── interfaz_analisis_cnn.py
│   ├── interfaz_ocupacion_actual.py
│   ├── interfaz_historial_ejecuciones.py
│   ├── interfaz_modelos_ia.py
│   ├── interfaz_evaluacion_modelos.py
│   └── modelos/
│       ├── cnn_puestos.py
│       └── cnn_puestos.pt
├── datalake/
├── docker-compose.yml
└── README.md
```

La lista es una selección de archivos relevantes; el repositorio incluye módulos adicionales de apoyo. El contenido de `datalake/` puede ser local y no estar versionado en Git.

## Requisitos

1. Docker Desktop con Docker Compose.
2. Git para clonar el repositorio.
3. Recursos suficientes para ejecutar SQL Server, el backend y Streamlit.
4. Para procesamiento de videos, archivos MP4 y configuraciones de puestos correspondientes.

Para desarrollo sin Docker se requiere un entorno Python compatible y las dependencias de cada componente.

## Instalación y ejecución con Docker

Clonar el repositorio:

```powershell
git clone https://github.com/cesarsac/SmartParking-AI.git
cd SmartParking-AI
```

Crear el archivo de variables de entorno a partir de la plantilla:

```powershell
Copy-Item .env.example .env
```

Editar `.env` y establecer una contraseña robusta para `MSSQL_SA_PASSWORD`. **No subir `.env` al repositorio.**

Construir e iniciar los contenedores:

```powershell
docker compose up -d --build
```

Verificar el estado:

```powershell
docker compose ps
docker compose logs backend --tail 40
```

Comprobar el backend:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

Abrir la interfaz en `http://127.0.0.1:8501` y la documentación interactiva de FastAPI en `http://127.0.0.1:8000/docs`.

Detener los servicios sin eliminar los datos persistentes:

```powershell
docker compose down
```

**Precaución:** no utilizar `docker compose down -v` si se desea conservar el volumen de SQL Server.

## Preparación de SQL Server

La base de datos se llama `SmartParkingDB`. Los scripts se encuentran en `database/`:

1. `01_create_database.sql`: creación de la base de datos.
2. `02_create_tables.sql`: definición del esquema.
3. `03_seed_data.sql`: datos iniciales de demostración.
4. `04_verificar_estructura_camaras.sql`: consultas de verificación de cámaras.

Para una instalación nueva, ejecutar los scripts aplicables en orden desde una herramienta SQL conectada al servidor. Revisar el contenido antes de ejecutarlos en una base de datos que ya tenga información.

### Tablas

| Tabla | Función |
|---|---|
| `Parqueaderos` | Información de parqueaderos |
| `Camaras` | Cámaras y fuentes de video |
| `Puestos` | Identificación, geometría y estado de los puestos |
| `ModelosIA` | Versiones y datos de los modelos |
| `EjecucionesAnalisis` | Registro de ejecuciones de análisis |
| `Detecciones` | Estados detectados por puesto y ejecución |
| `EvaluacionesModelosIA` | Resultados de evaluación de modelos |

## Funcionamiento de la CNN

La CNN recibe recortes RGB de **96 × 96 píxeles** de un puesto y devuelve una clasificación binaria: `LIBRE` u `OCUPADO`.

La arquitectura definida en `ml_pipeline/modelos/cnn_puestos.py` utiliza cuatro bloques convolucionales, normalización por lotes, activaciones ReLU, operaciones de pooling y una capa lineal final de dos salidas. El archivo `ml_pipeline/modelos/cnn_puestos.pt` contiene los pesos entrenados.

### Flujo de trabajo

1. Delimitar los puestos sobre un fotograma del video mediante `configurar_puestos.py`.
2. Generar recortes de imágenes mediante `generar_dataset.py`.
3. Etiquetar las imágenes mediante `etiquetar_puestos.py`.
4. Entrenar el modelo mediante `entrenar_cnn.py`.
5. Evaluar el modelo mediante los módulos de evaluación.
6. Procesar un video mediante `procesar_video_cnn.py` y consultar los resultados en la interfaz.

La evaluación con un video independiente se mantiene separada del conjunto utilizado para entrenar el modelo.

## Evaluación y resultados de referencia

En las pruebas realizadas durante el desarrollo:

- **Validación cruzada agrupada por puesto, cinco particiones:** accuracy promedio de CNN de **98,00 %** sobre el conjunto etiquetado de `demo.mp4`.
- **Video independiente `demo1.mp4`:** se evaluaron **105 imágenes etiquetadas** mediante el endpoint de inferencia; **105 predicciones correctas** en esa prueba.
- Matriz de confusión del video independiente, con clases `[LIBRE, OCUPADO]`: `[[49, 0], [0, 56]]`.

Estas cifras describen únicamente los conjuntos y condiciones de prueba mencionados. No sustituyen una evaluación en otros parqueaderos, cámaras y condiciones ambientales.

## API REST

La API ofrece operaciones para consultar puestos, cámaras, parqueaderos, detecciones, ejecuciones, ocupación y modelos de IA. Incluye además un endpoint de inferencia CNN.

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Comprobar disponibilidad del backend y del modelo |
| `GET` | `/api/estado` | Consultar estado del servicio |
| `GET` | `/api/puestos` | Consultar puestos |
| `GET` | `/api/ocupacion/actual` | Consultar ocupación registrada |
| `GET` | `/api/modelos/` | Consultar modelos de IA |
| `POST` | `/predict` | Clasificar una imagen codificada en Base64 |

Para la lista completa de rutas, parámetros y esquemas, consultar Swagger en `/docs`. Las rutas y métodos disponibles dependen de los routers registrados en el backend.

### Ejemplo de predicción

El endpoint `POST /predict` recibe un objeto JSON con la propiedad `imagen_base64`, que contiene una imagen JPEG o PNG codificada en Base64. La respuesta incluye `Estado`, `ProbabilidadLibre`, `ProbabilidadOcupado` y `Confianza`.

Ejemplo de prueba en PowerShell:

```powershell
$imagen = "C:\ruta\a\recorte_puesto.jpg"
$contenido = [Convert]::ToBase64String([IO.File]::ReadAllBytes($imagen))
$cuerpo = @{ imagen_base64 = $contenido } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" `
    -Method Post -ContentType "application/json" -Body $cuerpo
```

## Interfaz Streamlit

La interfaz principal está definida en `ml_pipeline/interfaz_smartparking.py` e integra módulos de etiquetado, análisis de video CNN, ocupación actual, historial de ejecuciones, modelos y evaluación.

## Seguridad y manejo de datos

- Mantener la contraseña de SQL Server exclusivamente en `.env` u otro gestor de secretos.
- No publicar contraseñas, credenciales ni datos privados.
- Revisar qué videos, imágenes y datasets pueden compartirse antes de publicarlos.
- Los puertos del ejemplo están vinculados a `127.0.0.1`, por lo que el acceso documentado es local.
- El endpoint de predicción clasifica imágenes; no realiza entrenamiento ni registra por sí mismo una detección en SQL Server.

## Estado del proyecto

Prototipo académico funcional con componentes de inferencia CNN, API REST, interfaz web y persistencia en SQL Server. Para un despliegue de producción se requieren pruebas adicionales de seguridad, rendimiento, recuperación y generalización del modelo.
