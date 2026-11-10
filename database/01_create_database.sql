USE master;
GO

IF DB_ID(N'SmartParkingDB') IS NULL
BEGIN
    CREATE DATABASE SmartParkingDB;
END;
GO

SELECT
    name AS NombreBaseDatos,
    state_desc AS Estado,
    recovery_model_desc AS ModeloRecuperacion
FROM sys.databases
WHERE name = N'SmartParkingDB';
GO