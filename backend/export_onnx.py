
import gc
import json
from pathlib import Path

import torch
import torch.nn as nn
import onnx
import numpy as np

from models.resnet_model import build_resnet50_model


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"

CHECKPOINT_PATH = MODEL_DIR / "resnet50_brain_tumor.pth"
ONNX_PATH = MODEL_DIR / "resnet50_brain_tumor.onnx"
METADATA_PATH = MODEL_DIR / "onnx_metadata.json"
CAM_WEIGHTS_PATH = MODEL_DIR / "gradcam_weights.npz"


class ResNet50ONNXWrapper(nn.Module):
    """
    Exports classification logits, intermediate features,
    and convolutional activations for analytical Grad-CAM.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)

        activations = self.model.layer4(x)

        pooled = self.model.avgpool(activations)
        pooled = torch.flatten(pooled, 1)

        features = self.model.fc[1](
            self.model.fc[0](pooled)
        )

        logits = self.model.fc[3](
            self.model.fc[2](features)
        )

        return logits, features, activations


def main():
    print("=" * 60)
    print("NeuroScan AI - ONNX Model Export")
    print("=" * 60)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    for path in (ONNX_PATH, METADATA_PATH, CAM_WEIGHTS_PATH):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    print("\n[1/6] Loading trained checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    idx_to_class = {
        int(k): v
        for k, v in checkpoint["idx_to_class"].items()
    }

    num_classes = len(class_names)

    print("Classes:", class_names)
    print("Class mapping:", idx_to_class)

    print("\n[2/6] Reconstructing ResNet50...")

    model = build_resnet50_model(
        num_classes=num_classes,
        freeze_backbone=True,
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.cpu()
    model.eval()

    del checkpoint
    gc.collect()

    wrapper = ResNet50ONNXWrapper(model)
    wrapper.eval()

    print("\n[3/6] Checking output shapes...")

    dummy_input = torch.randn(
        1, 3, 224, 224,
        dtype=torch.float32
    )

    with torch.no_grad():
        logits, features, activations = wrapper(dummy_input)
        original_logits = model(dummy_input)

    torch.testing.assert_close(logits, original_logits)

    print("Logits:", tuple(logits.shape))
    print("Features:", tuple(features.shape))
    print("Activations:", tuple(activations.shape))
    print("Wrapper output matches original model.")

    print("\n[4/6] Exporting ONNX model...")

    torch.onnx.export(
        wrapper,
        (dummy_input,),
        str(ONNX_PATH),
        export_params=True,
        opset_version=18,
        input_names=["input"],
        output_names=[
            "logits",
            "features",
            "activations"
        ],
        dynamo=True,
        external_data=False
    )

    print("\n[5/6] Validating ONNX model...")

    onnx.checker.check_model(str(ONNX_PATH))

    print("ONNX structural validation passed.")

    print("\n[6/6] Saving metadata and Grad-CAM weights...")

    np.savez_compressed(
        CAM_WEIGHTS_PATH,
        fc1_weight=model.fc[0].weight.detach().cpu().numpy(),
        fc2_weight=model.fc[3].weight.detach().cpu().numpy()
    )

    metadata = {
        "architecture": "ResNet50",
        "num_classes": num_classes,
        "class_names": class_names,
        "idx_to_class": idx_to_class,
        "input_name": "input",
        "input_shape": [1, 3, 224, 224],
        "input_dtype": "float32",
        "color_mode": "RGB",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "outputs": [
            "logits",
            "features",
            "activations"
        ],
        "gradcam_target": "layer4[-1]",
        "opset_version": 18,
        "source_checkpoint": CHECKPOINT_PATH.name
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    original_size = CHECKPOINT_PATH.stat().st_size / (1024 ** 2)
    onnx_size = ONNX_PATH.stat().st_size / (1024 ** 2)

    print("\n" + "=" * 60)
    print("ONNX EXPORT SUCCESSFUL")
    print("=" * 60)

    print(f"Original checkpoint: {original_size:.2f} MiB")
    print(f"ONNX model: {onnx_size:.2f} MiB")

    reduction = (1 - onnx_size / original_size) * 100

    print(f"Model file size reduction: {reduction:.2f}%")

    print("\nGenerated files:")
    print(ONNX_PATH)
    print(METADATA_PATH)
    print(CAM_WEIGHTS_PATH)

    print("\nOriginal checkpoint was not modified.")


if __name__ == "__main__":
    main()
