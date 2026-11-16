
# ============================================================
# SMARTPARKING AI - BACKEND FASTAPI + CNN
# Archivo: backend/Dockerfile
# ============================================================

FROM python:3.11-slim-bookworm

WORKDIR /proyecto

ENV PYTHONPATH=/proyecto

# ============================================================
# 1. DEPENDENCIAS DEL SISTEMA
# ============================================================

# Utilizar HTTPS para los repositorios de Debian.
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' \
    /etc/apt/sources.list.d/debian.sources

# Herramientas necesarias para instalar ODBC Driver 18.
RUN apt-get update && apt-get install -y \
    curl \
    gnupg \
    ca-certificates \
    unixodbc \
    && rm -rf /var/lib/apt/lists/*

# ============================================================
# 2. CONTROLADOR ODBC PARA SQL SERVER
# ============================================================

RUN curl -fsSL https://packages.microsoft.com/keys/microsoft.asc \
    | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft-prod.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
    > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y msodbcsql18 \
    && rm -rf /var/lib/apt/lists/*


# ============================================================
# 3. PYTORCH PARA INFERENCIA CNN EN CPU
# ============================================================

RUN pip install --no-cache-dir \
    torch \
    --index-url https://download.pytorch.org/whl/cpu


# ============================================================
# 4. DEPENDENCIAS PYTHON
# ============================================================

COPY backend/requirements.txt /proyecto/backend/requirements.txt

RUN pip install --no-cache-dir \
    -r /proyecto/backend/requirements.txt

# Dependencias adicionales para recibir y procesar imágenes.
RUN pip install --no-cache-dir \
    numpy \
    pillow


# ============================================================
# 5. CÓDIGO DEL BACKEND
# ============================================================

COPY backend /proyecto/backend


# ============================================================
# 6. ARQUITECTURA CNN
# ============================================================

# Copiar la definición de la red neuronal.
# Los pesos .pt se montarán mediante Docker Compose.
RUN mkdir -p /proyecto/ml_pipeline/modelos

COPY ml_pipeline/modelos/cnn_puestos.py \
    /proyecto/ml_pipeline/modelos/cnn_puestos.py


# ============================================================
# 7. CONFIGURACIÓN DEL SERVICIO
# ============================================================

EXPOSE 8000

CMD ["uvicorn", "backend.api.api_estado_sistema:api", \
     "--host", "0.0.0.0", "--port", "8000"]
