
import torch
from torch import nn


class ClasificadorPuestos(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            # Bloque convolucional 1
            nn.Conv2d(3, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloque convolucional 2
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloque convolucional 3
            nn.Conv2d(48, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloque convolucional 4
            nn.Conv2d(96, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            # Clasificador
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.net(x)
