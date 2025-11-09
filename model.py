# model.py
import torch
import torch.nn as nn

class DnCNN(nn.Module):
    """
    Lightweight CNN for image denoising using residual learning.
    """
    def __init__(self, channels=1, num_of_layers=17):
        super(DnCNN, self).__init__()
        features = 64
        layers = [
            nn.Conv2d(channels, features, 3, 1, 1),
            nn.ReLU(inplace=True)
        ]
        for _ in range(num_of_layers - 2):
            layers += [
                nn.Conv2d(features, features, 3, 1, 1, bias=False),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True)
            ]
        layers += [nn.Conv2d(features, channels, 3, 1, 1, bias=False)]
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass using residual learning: output = input - predicted_noise
        """
        noise = self.dncnn(x)
        return x - noise
