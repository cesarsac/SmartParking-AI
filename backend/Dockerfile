
FROM python:3.11-slim-bookworm

WORKDIR /proyecto

# Instalar herramientas necesarias para el controlador ODBC.
RUN apt-get update && apt-get install -y \
    curl \
    gnupg \
    ca-certificates \
    unixodbc \
    && rm -rf /var/lib/apt/lists/*

# Instalar ODBC Driver 18 para SQL Server.
RUN curl -fsSL https://packages.microsoft.com/keys/microsoft.asc \
    | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/microsoft-prod.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
    > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y msodbcsql18 \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependencias Python del backend.
COPY backend/requirements.txt /proyecto/backend/requirements.txt

RUN pip install --no-cache-dir \
    -r /proyecto/backend/requirements.txt

# Copiar el código del backend.
COPY backend /proyecto/backend

EXPOSE 8000

CMD ["uvicorn", "backend.api.api_estado_sistema:api", \
     "--host", "0.0.0.0", "--port", "8000"]
