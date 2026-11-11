
USE SmartParkingDB;
GO

-- ============================================
-- SMARTPARKING AI
-- Script 02: Creación de tablas
-- SQL Server 2022
-- ============================================

-- 1. PARQUEADEROS
IF OBJECT_ID('dbo.Parqueaderos', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.Parqueaderos (
        ParqueaderoID INT IDENTITY(1,1) PRIMARY KEY,
        Nombre NVARCHAR(150) NOT NULL,
        Ubicacion NVARCHAR(250) NULL,
        Descripcion NVARCHAR(500) NULL,
        Activo BIT NOT NULL DEFAULT 1,
        FechaCreacion DATETIME2 NOT NULL DEFAULT SYSDATETIME()
    );
END;
GO

-- 2. CAMARAS
IF OBJECT_ID('dbo.Camaras', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.Camaras (
        CamaraID INT IDENTITY(1,1) PRIMARY KEY,
        ParqueaderoID INT NOT NULL,
        Nombre NVARCHAR(100) NOT NULL,
        FuenteVideo NVARCHAR(500) NULL,
        TipoFuente NVARCHAR(20) NOT NULL DEFAULT 'MP4',
        Activa BIT NOT NULL DEFAULT 1,
        FechaCreacion DATETIME2 NOT NULL DEFAULT SYSDATETIME(),

        CONSTRAINT FK_Camaras_Parqueaderos
            FOREIGN KEY (ParqueaderoID)
            REFERENCES dbo.Parqueaderos(ParqueaderoID),

        CONSTRAINT CK_Camaras_TipoFuente
            CHECK (TipoFuente IN ('MP4', 'RTSP', 'USB'))
    );
END;
GO

-- 3. PUESTOS
IF OBJECT_ID('dbo.Puestos', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.Puestos (
        PuestoID INT IDENTITY(1,1) PRIMARY KEY,
        ParqueaderoID INT NOT NULL,
        CamaraID INT NOT NULL,
        Codigo NVARCHAR(30) NOT NULL,
        CoordenadasJSON NVARCHAR(MAX) NOT NULL,
        EstadoActual NVARCHAR(20) NOT NULL DEFAULT 'DESCONOCIDO',
        Activo BIT NOT NULL DEFAULT 1,
        FechaActualizacion DATETIME2 NULL,

        CONSTRAINT FK_Puestos_Parqueaderos
            FOREIGN KEY (ParqueaderoID)
            REFERENCES dbo.Parqueaderos(ParqueaderoID),

        CONSTRAINT FK_Puestos_Camaras
            FOREIGN KEY (CamaraID)
            REFERENCES dbo.Camaras(CamaraID),

        CONSTRAINT UQ_Puestos_Parqueadero_Codigo
            UNIQUE (ParqueaderoID, Codigo),

        CONSTRAINT CK_Puestos_Estado
            CHECK (EstadoActual IN ('LIBRE', 'OCUPADO', 'DESCONOCIDO')),

        CONSTRAINT CK_Puestos_CoordenadasJSON
            CHECK (ISJSON(CoordenadasJSON) = 1)
    );
END;
GO

-- 4. MODELOS DE INTELIGENCIA ARTIFICIAL
IF OBJECT_ID('dbo.ModelosIA', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.ModelosIA (
        ModeloID INT IDENTITY(1,1) PRIMARY KEY,
        Nombre NVARCHAR(150) NOT NULL,
        Version NVARCHAR(30) NOT NULL,
        Arquitectura NVARCHAR(100) NULL,
        RutaModelo NVARCHAR(500) NULL,
        PrecisionModelo FLOAT NULL,
        FechaEntrenamiento DATETIME2 NULL,
        Activo BIT NOT NULL DEFAULT 1,

        CONSTRAINT CK_ModelosIA_Precision
            CHECK (PrecisionModelo BETWEEN 0 AND 1)
    );
END;
GO

-- 5. DETECCIONES
IF OBJECT_ID('dbo.Detecciones', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.Detecciones (
        DeteccionID BIGINT IDENTITY(1,1) PRIMARY KEY,
        PuestoID INT NOT NULL,
        CamaraID INT NOT NULL,
        ModeloID INT NULL,
        EstadoDetectado NVARCHAR(20) NOT NULL,
        Confianza FLOAT NULL,
        FechaDeteccion DATETIME2 NOT NULL DEFAULT SYSDATETIME(),
        Fotograma INT NULL,
        RutaImagen NVARCHAR(500) NULL,

        CONSTRAINT FK_Detecciones_Puestos
            FOREIGN KEY (PuestoID)
            REFERENCES dbo.Puestos(PuestoID),

        CONSTRAINT FK_Detecciones_Camaras
            FOREIGN KEY (CamaraID)
            REFERENCES dbo.Camaras(CamaraID),

        CONSTRAINT FK_Detecciones_ModelosIA
            FOREIGN KEY (ModeloID)
            REFERENCES dbo.ModelosIA(ModeloID),

        CONSTRAINT CK_Detecciones_Estado
            CHECK (EstadoDetectado IN ('LIBRE', 'OCUPADO')),

        CONSTRAINT CK_Detecciones_Confianza
            CHECK (Confianza BETWEEN 0 AND 1)
    );
END;
GO

-- 6. INDICES PARA CONSULTAS DE HISTORIAL
IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = 'IX_Detecciones_Puesto_Fecha'
      AND object_id = OBJECT_ID('dbo.Detecciones')
)
BEGIN
    CREATE INDEX IX_Detecciones_Puesto_Fecha
    ON dbo.Detecciones(PuestoID, FechaDeteccion DESC);
END;
GO

-- 7. VERIFICAR TABLAS CREADAS
SELECT
    t.name AS NombreTabla,
    COUNT(c.column_id) AS NumeroColumnas
FROM sys.tables t
INNER JOIN sys.columns c
    ON t.object_id = c.object_id
WHERE t.schema_id = SCHEMA_ID('dbo')
  AND t.name IN (
      'Parqueaderos',
      'Camaras',
      'Puestos',
      'ModelosIA',
      'Detecciones'
  )
GROUP BY t.name
ORDER BY t.name;
GO
