
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader

from ml_pipeline.modelos.cnn_puestos import ClasificadorPuestos


RAIZ = Path(__file__).resolve().parents[1]
DATASET = RAIZ / "datalake" / "dataset"
CSV = DATASET / "etiquetas.csv"
IMAGENES = DATASET / "imagenes"
SALIDA = RAIZ / "ml_pipeline" / "modelos" / "cnn_puestos.pt"

SEMILLA = 42
EPOCAS = 30
BATCH_SIZE = 4
TASA_APRENDIZAJE = 0.001

random.seed(SEMILLA)
np.random.seed(SEMILLA)
torch.manual_seed(SEMILLA)


class DatasetPuestos(Dataset):
    def __init__(self, registros):
        self.registros = registros

    def __len__(self):
        return len(self.registros)

    def __getitem__(self, indice):
        registro = self.registros[indice]
        ruta = IMAGENES / registro["Archivo"]

        with Image.open(ruta) as imagen:
            imagen = imagen.convert("RGB")
            imagen = imagen.resize((96, 96))
            datos = np.asarray(imagen, dtype=np.float32).copy()

        tensor = torch.from_numpy(
            datos.transpose(2, 0, 1)
        ) / 255.0

        tensor = (tensor - 0.5) / 0.5

        etiqueta = int(registro["Etiqueta"])

        return tensor, torch.tensor(etiqueta, dtype=torch.long)


def cargar_registros():
    with CSV.open("r", encoding="utf-8-sig", newline="") as archivo:
        registros = list(csv.DictReader(archivo))

    registros = [
        r for r in registros
        if r["Etiqueta"].strip() in ("0", "1")
    ]

    if not registros:
        raise RuntimeError("No hay imágenes etiquetadas.")

    for registro in registros:
        ruta = IMAGENES / registro["Archivo"]
        if not ruta.is_file():
            raise FileNotFoundError(ruta)

    return registros



def separar_por_puesto(registros):
    """
    Divide los datos por puestos completos.

    - 16 puestos para entrenamiento.
    - 4 puestos para validación.
    - Evita compartir puestos entre conjuntos.
    - Comprueba que ambos conjuntos tengan las dos clases.
    """

    puestos_validacion = {
        "P006",
        "P015",
        "P017",
        "P018"
    }

    puestos_disponibles = {
        r["Puesto"] for r in registros
    }

    faltantes = puestos_validacion - puestos_disponibles

    if faltantes:
        raise RuntimeError(
            f"No existen los puestos de validación: {faltantes}"
        )

    entrenamiento = [
        r for r in registros
        if r["Puesto"] not in puestos_validacion
    ]

    validacion = [
        r for r in registros
        if r["Puesto"] in puestos_validacion
    ]

    clases_ent = {
        int(r["Etiqueta"]) for r in entrenamiento
    }

    clases_val = {
        int(r["Etiqueta"]) for r in validacion
    }

    if clases_ent != {0, 1}:
        raise RuntimeError(
            "El entrenamiento no contiene ambas clases."
        )

    if clases_val != {0, 1}:
        raise RuntimeError(
            "La validación no contiene ambas clases."
        )

    print("\nDISTRIBUCIÓN DEL DATASET")
    print("------------------------")

    for nombre, conjunto in [
        ("Entrenamiento", entrenamiento),
        ("Validación", validacion)
    ]:
        libres = sum(
            r["Etiqueta"] == "0" for r in conjunto
        )

        ocupados = sum(
            r["Etiqueta"] == "1" for r in conjunto
        )

        print(
            f"{nombre}: {len(conjunto)} imágenes "
            f"| Libres: {libres} "
            f"| Ocupados: {ocupados}"
        )

    return sorted(puestos_validacion), entrenamiento, validacion


def evaluar(modelo, cargador, criterio, dispositivo):
    modelo.eval()
    perdida_total = 0.0
    correctos = 0
    total = 0

    with torch.no_grad():
        for imagenes, etiquetas in cargador:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)

            salidas = modelo(imagenes)
            perdida = criterio(salidas, etiquetas)

            cantidad = etiquetas.size(0)
            perdida_total += perdida.item() * cantidad
            correctos += (
                salidas.argmax(dim=1) == etiquetas
            ).sum().item()
            total += cantidad

    return perdida_total / total, correctos / total


def entrenar():
    registros = cargar_registros()

    puesto_val, registros_ent, registros_val = separar_por_puesto(
        registros
    )

    print("SMARTPARKING AI - ENTRENAMIENTO CNN")
    print("----------------------------------")
    print(f"Total de imágenes: {len(registros)}")
    print(f"Entrenamiento: {len(registros_ent)}")
    print(f"Validación: {len(registros_val)}")
    print(f"Puesto reservado para validación: {puesto_val}")

    dispositivo = torch.device("cpu")
    modelo = ClasificadorPuestos().to(dispositivo)

    cargador_ent = DataLoader(
        DatasetPuestos(registros_ent),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    cargador_val = DataLoader(
        DatasetPuestos(registros_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=TASA_APRENDIZAJE
    )

    mejor_perdida = float("inf")

    for epoca in range(1, EPOCAS + 1):
        modelo.train()
        perdida_acumulada = 0.0
        total = 0

        for imagenes, etiquetas in cargador_ent:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)

            optimizador.zero_grad()
            salidas = modelo(imagenes)
            perdida = criterio(salidas, etiquetas)
            perdida.backward()
            optimizador.step()

            cantidad = etiquetas.size(0)
            perdida_acumulada += perdida.item() * cantidad
            total += cantidad

        perdida_ent = perdida_acumulada / total
        perdida_val, exactitud_val = evaluar(
            modelo, cargador_val, criterio, dispositivo
        )

        print(
            f"Época {epoca:02d}/{EPOCAS} | "
            f"Loss entrenamiento: {perdida_ent:.4f} | "
            f"Loss validación: {perdida_val:.4f} | "
            f"Accuracy validación: {exactitud_val:.2%}"
        )

        if perdida_val < mejor_perdida:
            mejor_perdida = perdida_val
            SALIDA.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                "model_state_dict": modelo.state_dict(),
                "clases": {"LIBRE": 0, "OCUPADO": 1},
                "tamano_imagen": [96, 96],
                "normalizacion": {
                    "media": [0.5, 0.5, 0.5],
                    "desviacion": [0.5, 0.5, 0.5]
                },
                "puesto_validacion": puesto_val,
                "epoca": epoca,
                "loss_validacion": perdida_val
            }, SALIDA)

    print("----------------------------------")
    print("Entrenamiento finalizado.")
    print(f"Mejor pérdida de validación: {mejor_perdida:.4f}")
    print(f"Modelo guardado en: {SALIDA}")


if __name__ == "__main__":
    entrenar()
