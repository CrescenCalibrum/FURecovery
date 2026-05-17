from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class CifarSmallCNN(nn.Module):
    """CIFAR-10 小型 CNN。

    设计要点：
    1. `forward_features` 暴露倒数第二层特征，供 DP 类原型统计使用。
    2. `classifier` 单独命名，后续 LDA/QDA 重建分类头时可以直接替换。
    """

    def __init__(self, num_classes: int = 10, feature_dim: int = 128):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, feature_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return self.projector(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return self.classifier(features)


def build_model(name: str, num_classes: int = 10, feature_dim: int = 128) -> nn.Module:
    name = name.lower()
    if name in {"cifar_cnn", "small_cnn", "cnn"}:
        return CifarSmallCNN(num_classes=num_classes, feature_dim=feature_dim)
    raise ValueError(f"Unknown model: {name}")
