from typing import Any

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class BrainTumorCNN(nn.Module):
    """Compact CNN trained from scratch for the project baseline."""

    def __init__(self, num_classes: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 16),
            self._block(16, 32),
            self._block(32, 64),
            self._block(64, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _block(input_channels: int, output_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, inputs):
        features = self.features(inputs)
        pooled = self.pool(features)
        return self.classifier(pooled)


def build_model(
    config: dict[str, Any],
    pretrained: bool | None = None,
) -> nn.Module:
    model_config = config["model"]
    model_name = model_config["name"]

    if model_name == "custom_cnn":
        return BrainTumorCNN(
            num_classes=model_config["num_classes"],
            dropout=model_config.get("dropout", 0.35),
        )

    if model_name != "resnet18":
        raise ValueError(f"Modelo no soportado: {model_name}")

    use_pretrained = model_config["pretrained"] if pretrained is None else pretrained
    weights = ResNet18_Weights.DEFAULT if use_pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, model_config["num_classes"])
    return model


def configure_frozen_classifier(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def configure_layer4_finetuning(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def configure_full_finetuning(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = True


def set_frozen_batch_norm_to_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            parameters = list(module.parameters())
            if parameters and not any(parameter.requires_grad for parameter in parameters):
                module.eval()


def get_feature_layer(model: nn.Module) -> nn.Module:
    if hasattr(model, "avgpool"):
        return model.avgpool
    if hasattr(model, "pool"):
        return model.pool
    raise ValueError("No se encontro una capa de features compatible.")


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    if hasattr(model, "features"):
        convolution_layers = [
            module for module in model.features.modules() if isinstance(module, nn.Conv2d)
        ]
        if convolution_layers:
            return convolution_layers[-1]
    raise ValueError("No se encontro una capa convolucional para Grad-CAM.")
