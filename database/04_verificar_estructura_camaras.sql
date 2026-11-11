
USE SmartParkingDB;
GO

-- 1. Consultar columnas, tipos de datos y nulabilidad
SELECT
    c.column_id AS Orden,
    c.name AS Columna,
    t.name AS TipoDato,
    c.max_length AS LongitudBytes,
    c.is_nullable AS PermiteNulos,
    c.is_identity AS EsIdentity,
    dc.definition AS ValorPorDefecto
FROM sys.columns AS c
INNER JOIN sys.types AS t
    ON c.user_type_id = t.user_type_id
LEFT JOIN sys.default_constraints AS dc
    ON c.default_object_id = dc.object_id
WHERE c.object_id = OBJECT_ID(N'dbo.Camaras')
ORDER BY c.column_id;
GO

-- 2. Consultar relaciones con otras tablas
SELECT
    fk.name AS Restriccion,
    OBJECT_NAME(fkc.parent_object_id) AS TablaOrigen,
    pc.name AS ColumnaOrigen,
    OBJECT_NAME(fkc.referenced_object_id) AS TablaDestino,
    rc.name AS ColumnaDestino
FROM sys.foreign_key_columns AS fkc
INNER JOIN sys.foreign_keys AS fk
    ON fk.object_id = fkc.constraint_object_id
INNER JOIN sys.columns AS pc
    ON pc.object_id = fkc.parent_object_id
   AND pc.column_id = fkc.parent_column_id
INNER JOIN sys.columns AS rc
    ON rc.object_id = fkc.referenced_object_id
   AND rc.column_id = fkc.referenced_column_id
WHERE fkc.parent_object_id = OBJECT_ID(N'dbo.Camaras')
   OR fkc.referenced_object_id = OBJECT_ID(N'dbo.Camaras');
GO

-- 3. Consultar cámaras existentes
SELECT *
FROM dbo.Camaras;
GO
