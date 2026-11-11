
USE SmartParkingDB;
GO

SET NOCOUNT ON;
SET XACT_ABORT ON;

BEGIN TRY
    BEGIN TRANSACTION;

    DECLARE @ParqueaderoID INT;
    DECLARE @CamaraID INT;
    DECLARE @Numero INT = 1;
    DECLARE @Codigo NVARCHAR(20);

    -- 1. Crear parqueadero de demostracion
    SELECT @ParqueaderoID = ParqueaderoID
    FROM dbo.Parqueaderos
    WHERE Nombre = N'Parqueadero Demo SmartParking';

    IF @ParqueaderoID IS NULL
    BEGIN
        INSERT INTO dbo.Parqueaderos (Nombre, Ubicacion, Descripcion)
        VALUES (
            N'Parqueadero Demo SmartParking',
            N'Medellin, Colombia',
            N'Parqueadero de pruebas para SmartParking AI'
        );

        SET @ParqueaderoID = SCOPE_IDENTITY();
    END;

    -- 2. Crear camara de demostracion
    SELECT @CamaraID = CamaraID
    FROM dbo.Camaras
    WHERE ParqueaderoID = @ParqueaderoID
      AND Nombre = N'Camara Demo 01';

    IF @CamaraID IS NULL
    BEGIN
        INSERT INTO dbo.Camaras
            (ParqueaderoID, Nombre, FuenteVideo, TipoFuente)
        VALUES
            (@ParqueaderoID, N'Camara Demo 01',
             N'datalake/videos/demo.mp4', N'MP4');

        SET @CamaraID = SCOPE_IDENTITY();
    END;

    -- 3. Crear cinco puestos de prueba
    WHILE @Numero <= 5
    BEGIN
        SET @Codigo = N'P' +
            RIGHT(N'000' + CONVERT(NVARCHAR(3), @Numero), 3);

        IF NOT EXISTS (
            SELECT 1
            FROM dbo.Puestos
            WHERE ParqueaderoID = @ParqueaderoID
              AND Codigo = @Codigo
        )
        BEGIN
            INSERT INTO dbo.Puestos
                (ParqueaderoID, CamaraID, Codigo, CoordenadasJSON)
            VALUES
                (@ParqueaderoID, @CamaraID, @Codigo,
                 N'[[0,0],[100,0],[100,100],[0,100]]');
        END;

        SET @Numero += 1;
    END;

    COMMIT TRANSACTION;
    PRINT N'Datos iniciales insertados o verificados correctamente.';

END TRY
BEGIN CATCH
    IF @@TRANCOUNT > 0
        ROLLBACK TRANSACTION;

    THROW;
END CATCH;
GO

-- 4. Comprobar cantidad de registros
SELECT N'Parqueaderos' AS Tabla, COUNT(*) AS Registros
FROM dbo.Parqueaderos
UNION ALL
SELECT N'Camaras', COUNT(*) FROM dbo.Camaras
UNION ALL
SELECT N'Puestos', COUNT(*) FROM dbo.Puestos
UNION ALL
SELECT N'ModelosIA', COUNT(*) FROM dbo.ModelosIA
UNION ALL
SELECT N'Detecciones', COUNT(*) FROM dbo.Detecciones;
GO

-- 5. Consultar puestos de demostracion
SELECT
    p.Codigo,
    p.EstadoActual,
    p.CoordenadasJSON,
    c.Nombre AS Camara,
    c.TipoFuente
FROM dbo.Puestos AS p
INNER JOIN dbo.Camaras AS c
    ON c.CamaraID = p.CamaraID
INNER JOIN dbo.Parqueaderos AS q
    ON q.ParqueaderoID = p.ParqueaderoID
WHERE q.Nombre = N'Parqueadero Demo SmartParking'
ORDER BY p.Codigo;
GO
