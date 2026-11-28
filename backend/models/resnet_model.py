
import torch
import torch.nn as nn
from torchvision import models
from typing import Tuple


def build_resnet50_model(
    num_classes: int = 4,
    freeze_backbone: bool = True,
    pretrained: bool = True
) -> nn.Module:
    """
    Builds a ResNet50 model.

    pretrained=True:
        Loads ImageNet pretrained weights (useful during training).

    pretrained=False:
        Builds the architecture without downloading ImageNet weights
        (useful during inference when loading a trained checkpoint).
    """

    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

        for param in model.layer4.parameters():
            param.requires_grad = True

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )

    return model


def get_parameter_counts(model: nn.Module) -> Tuple[int, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    return total_params, trainable_params


if __name__ == "__main__":
    model = build_resnet50_model(
        num_classes=4,
        freeze_backbone=True,
        pretrained=True
    )

    total, trainable = get_parameter_counts(model)

    print(f"Total Parameters: {total:,}")
    print(f"Trainable Parameters: {trainable:,}")
    print(f"Backbone frozen: {total > trainable}")
