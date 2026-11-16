USE SmartParkingDB;
GO

-- ============================================================
-- SMARTPARKING AI - CREACION DE TABLAS
-- Archivo: database/02_create_tables.sql
-- SQL Server 2022
--
-- Basado en el esquema verificado de SmartParkingDB.
-- Crea objetos faltantes; no modifica tablas existentes.
-- ============================================================

SET NOCOUNT ON;
GO

-- 1. PARQUEADEROS
IF OBJECT_ID(N'dbo.Parqueaderos', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.Parqueaderos (
        ParqueaderoID INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        Nombre NVARCHAR(150) NOT NULL,
        Ubicacion NVARCHAR(250) NULL,
        Descripcion NVARCHAR(500) NULL,
        Activo BIT NOT NULL DEFAULT (1),
        FechaCreacion DATETIME2(7) NOT NULL DEFAULT (SYSDATETIME())
    );
END;
GO

-- 2. CAMARAS
IF OBJECT_ID(N'dbo.Camaras', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.Camaras (
        CamaraID INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        ParqueaderoID INT NOT NULL,
        Nombre NVARCHAR(100) NOT NULL,
        FuenteVideo NVARCHAR(500) NULL,
        TipoFuente NVARCHAR(20) NOT NULL DEFAULT ('MP4'),
        Activa BIT NOT NULL DEFAULT (1),
        FechaCreacion DATETIME2(7) NOT NULL DEFAULT (SYSDATETIME()),
        CONSTRAINT FK_Camaras_Parqueaderos FOREIGN KEY (ParqueaderoID)
            REFERENCES dbo.Parqueaderos(ParqueaderoID),
        CONSTRAINT CK_Camaras_TipoFuente CHECK (TipoFuente IN ('MP4', 'RTSP', 'USB'))
    );
END;
GO

-- 3. PUESTOS
IF OBJECT_ID(N'dbo.Puestos', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.Puestos (
        PuestoID INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        ParqueaderoID INT NOT NULL,
        CamaraID INT NOT NULL,
        Codigo NVARCHAR(30) NOT NULL,
        CoordenadasJSON NVARCHAR(MAX) NOT NULL,
        EstadoActual NVARCHAR(20) NOT NULL DEFAULT ('DESCONOCIDO'),
        Activo BIT NOT NULL DEFAULT (1),
        FechaActualizacion DATETIME2(7) NULL,
        CONSTRAINT FK_Puestos_Parqueaderos FOREIGN KEY (ParqueaderoID)
            REFERENCES dbo.Parqueaderos(ParqueaderoID),
        CONSTRAINT FK_Puestos_Camaras FOREIGN KEY (CamaraID)
            REFERENCES dbo.Camaras(CamaraID),
        CONSTRAINT UQ_Puestos_Parqueadero_Codigo UNIQUE (ParqueaderoID, Codigo),
        CONSTRAINT CK_Puestos_Estado CHECK (EstadoActual IN ('LIBRE', 'OCUPADO', 'DESCONOCIDO')),
        CONSTRAINT CK_Puestos_CoordenadasJSON CHECK (ISJSON(CoordenadasJSON) = 1)
    );
END;
GO

-- 4. MODELOS DE INTELIGENCIA ARTIFICIAL
IF OBJECT_ID(N'dbo.ModelosIA', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.ModelosIA (
        ModeloID INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        Nombre NVARCHAR(150) NOT NULL,
        Version NVARCHAR(30) NOT NULL,
        Arquitectura NVARCHAR(100) NULL,
        RutaModelo NVARCHAR(500) NULL,
        PrecisionModelo FLOAT NULL,
        FechaEntrenamiento DATETIME2(7) NULL,
        Activo BIT NOT NULL DEFAULT (1),
        CONSTRAINT CK_ModelosIA_Precision CHECK (PrecisionModelo BETWEEN 0 AND 1)
    );
END;
GO

-- 5. EJECUCIONES DE ANALISIS
IF OBJECT_ID(N'dbo.EjecucionesAnalisis', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.EjecucionesAnalisis (
        EjecucionID BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        NombreVideo NVARCHAR(255) NOT NULL,
        FechaInicio DATETIME2(7) NOT NULL DEFAULT (SYSDATETIME()),
        FechaFin DATETIME2(7) NULL,
        Estado NVARCHAR(20) NOT NULL DEFAULT ('EN_PROCESO'),
        CONSTRAINT CK_EjecucionesAnalisis_Estado
            CHECK (Estado IN ('EN_PROCESO', 'FINALIZADO', 'FALLIDO'))
    );
END;
GO

-- 6. DETECCIONES
IF OBJECT_ID(N'dbo.Detecciones', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.Detecciones (
        DeteccionID BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        PuestoID INT NOT NULL,
        CamaraID INT NOT NULL,
        ModeloID INT NULL,
        EstadoDetectado NVARCHAR(20) NOT NULL,
        Confianza FLOAT NULL,
        FechaDeteccion DATETIME2(7) NOT NULL DEFAULT (SYSDATETIME()),
        Fotograma INT NULL,
        RutaImagen NVARCHAR(500) NULL,
        EjecucionID BIGINT NULL,
        CONSTRAINT FK_Detecciones_Puestos FOREIGN KEY (PuestoID)
            REFERENCES dbo.Puestos(PuestoID),
        CONSTRAINT FK_Detecciones_Camaras FOREIGN KEY (CamaraID)
            REFERENCES dbo.Camaras(CamaraID),
        CONSTRAINT FK_Detecciones_ModelosIA FOREIGN KEY (ModeloID)
            REFERENCES dbo.ModelosIA(ModeloID),
        CONSTRAINT FK_Detecciones_EjecucionesAnalisis FOREIGN KEY (EjecucionID)
            REFERENCES dbo.EjecucionesAnalisis(EjecucionID),
        CONSTRAINT CK_Detecciones_Estado CHECK (EstadoDetectado IN ('LIBRE', 'OCUPADO')),
        CONSTRAINT CK_Detecciones_Confianza CHECK (Confianza BETWEEN 0 AND 1)
    );
END;
GO

-- 7. EVALUACIONES DE MODELOS DE IA
IF OBJECT_ID(N'dbo.EvaluacionesModelosIA', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.EvaluacionesModelosIA (
        EvaluacionID INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        ModeloID INT NOT NULL,
        FechaEvaluacion DATETIME2(7) NOT NULL DEFAULT (SYSDATETIME()),
        Dataset NVARCHAR(250) NOT NULL,
        TipoEvaluacion NVARCHAR(50) NOT NULL,
        TotalMuestras INT NOT NULL,
        Accuracy FLOAT NULL,
        Precision FLOAT NULL,
        Recall FLOAT NULL,
        F1Score FLOAT NULL,
        LossValidacion FLOAT NULL,
        MatrizConfusion NVARCHAR(MAX) NULL,
        Observaciones NVARCHAR(1000) NULL,
        CONSTRAINT FK_Evaluaciones_ModelosIA FOREIGN KEY (ModeloID)
            REFERENCES dbo.ModelosIA(ModeloID),
        CONSTRAINT CK_Evaluaciones_TotalMuestras CHECK (TotalMuestras >= 0),
        CONSTRAINT CK_Evaluaciones_Metricas CHECK (
            (Accuracy IS NULL OR Accuracy BETWEEN 0 AND 1)
            AND (Precision IS NULL OR Precision BETWEEN 0 AND 1)
            AND (Recall IS NULL OR Recall BETWEEN 0 AND 1)
            AND (F1Score IS NULL OR F1Score BETWEEN 0 AND 1)
        )
    );
END;
GO

-- 8. INDICE PARA HISTORIAL DE DETECCIONES
IF OBJECT_ID(N'dbo.Detecciones', N'U') IS NOT NULL
   AND NOT EXISTS (
       SELECT 1
       FROM sys.indexes
       WHERE object_id = OBJECT_ID(N'dbo.Detecciones')
         AND name = N'IX_Detecciones_Puesto_Fecha'
   )
BEGIN
    CREATE NONCLUSTERED INDEX IX_Detecciones_Puesto_Fecha
        ON dbo.Detecciones(PuestoID ASC, FechaDeteccion DESC);
END;
GO

-- 9. VERIFICACION FINAL
SELECT
    t.name AS NombreTabla,
    COUNT(c.column_id) AS NumeroColumnas
FROM sys.tables AS t
INNER JOIN sys.columns AS c ON c.object_id = t.object_id
WHERE t.schema_id = SCHEMA_ID(N'dbo')
  AND t.name IN (
      N'Parqueaderos', N'Camaras', N'Puestos', N'ModelosIA',
      N'EjecucionesAnalisis', N'Detecciones', N'EvaluacionesModelosIA'
  )
GROUP BY t.name
ORDER BY t.name;
GO
