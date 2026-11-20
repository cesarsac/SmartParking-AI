
# ============================================================
# SMARTPARKING AI - FRONTEND STREAMLIT Y CNN
# ============================================================

FROM python:3.11-slim-bookworm

WORKDIR /proyecto

ENV PYTHONPATH=/proyecto
# Dependencias del sistema para OpenCV y video.
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgl1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Instalar PyTorch para CPU.
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# Dependencias del frontend, procesamiento y evaluación de modelos.
# Se amplía el tiempo de espera por posibles descargas lentas.
RUN pip install --no-cache-dir --timeout 300 --retries 10 \
    streamlit \
    opencv-python-headless \
    numpy \
    pandas \
    pillow \
    requests \
    shapely \
    matplotlib \
    plotly \
    python-dotenv \
    scikit-learn

# Copiar código del proyecto.
COPY ml_pipeline /proyecto/ml_pipeline

# Crear carpeta de datos.
RUN mkdir -p /proyecto/datalake

EXPOSE 8501

# Iniciar interfaz principal.
CMD ["streamlit", "run", \
     "ml_pipeline/interfaz_smartparking.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
