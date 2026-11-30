
import gc
import json
import random
from pathlib import Path

import numpy as np
import torch
import onnxruntime as ort
from PIL import Image

from models.resnet_model import build_resnet50_model
from services.gradcam_service import GradCamService
from services.onnx_gradcam_service import OnnxGradCamService
from compare_onnx import preprocess_onnx


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"

TEST_DIR = Path(
    r"D:\SEM 5 all projects\Brain Tumor Dataset\Testing"
)

IMAGES_PER_CLASS = 5
SEED = 42

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def pytorch_heatmap(model, input_tensor, target_index):

    captured = {}

    def forward_hook(module, inputs, output):
        captured["activations"] = output

    handle = model.layer4[-1].register_forward_hook(
        forward_hook
    )

    try:
        with torch.enable_grad():

            x = input_tensor.clone().detach()
            x.requires_grad_(True)

            logits = model(x)
            activations = captured["activations"]

            gradients = torch.autograd.grad(
                logits[0, target_index],
                activations
            )[0]

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            cam = torch.relu(
                (weights * activations).sum(dim=1)
            )

            cam = cam.squeeze().detach().cpu().numpy()

            cam_min = float(cam.min())
            cam_max = float(cam.max())

            if cam_max > cam_min:
                cam = (
                    (cam - cam_min)
                    / (cam_max - cam_min)
                )
            else:
                cam = np.zeros_like(cam)

            return cam

    finally:
        handle.remove()


def compare_heatmaps(a, b):

    diff = np.abs(a - b)

    relative_error = (
        np.linalg.norm(a - b)
        / max(np.linalg.norm(a), 1e-12)
    )

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator > 0:
        similarity = float(
            np.sum(a * b) / denominator
        )
        similarity = float(
            np.clip(similarity, -1.0, 1.0)
        )
    else:
        similarity = (
            1.0 if np.array_equal(a, b) else 0.0
        )

    return {
        "max_error": float(diff.max()),
        "mean_error": float(diff.mean()),
        "relative_error": float(relative_error),
        "cosine_similarity": similarity
    }


def main():

    print("=" * 70)
    print("NEUROSCAN AI - GRAD-CAM COMPARISON")
    print("=" * 70)

    metadata = json.loads(
        (MODEL_DIR / "onnx_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    class_names = metadata["class_names"]

    print("\nLoading PyTorch model...")

    checkpoint = torch.load(
        MODEL_DIR / "resnet50_brain_tumor.pth",
        map_location="cpu",
        weights_only=True
    )

    model = build_resnet50_model(
        num_classes=4,
        freeze_backbone=True,
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    del checkpoint
    gc.collect()

    print("Loading ONNX model...")

    session = ort.InferenceSession(
        str(MODEL_DIR / "resnet50_brain_tumor.onnx"),
        providers=["CPUExecutionProvider"]
    )

    pt_gradcam = GradCamService(
        model, torch.device("cpu")
    )

    onnx_gradcam = OnnxGradCamService()

    rng = random.Random(SEED)

    total = 0
    passed = 0
    failed = 0
    completed = 0

    worst_max_error = 0.0
    worst_mean_error = 0.0
    worst_relative_error = 0.0
    lowest_similarity = 1.0
    worst_overlay_mae = 0.0

    for actual_class in class_names:

        folder = TEST_DIR / actual_class

        files = sorted(
            p for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in VALID_EXTENSIONS
        )

        selected = rng.sample(
            files,
            min(IMAGES_PER_CLASS, len(files))
        )

        print("\n" + "-" * 70)
        print("ACTUAL CLASS:", actual_class.upper())
        print("-" * 70)

        for path in selected:

            total += 1

            try:

                with Image.open(path) as img:
                    image = img.convert("RGB")

                x = preprocess_onnx(image, metadata)
                torch_input = torch.from_numpy(x)

                with torch.no_grad():
                    pt_logits = model(torch_input)

                logits, features, activations = (
                    session.run(
                        ["logits", "features", "activations"],
                        {"input": x}
                    )
                )

                pt_index = int(pt_logits.argmax().item())
                ort_index = int(np.argmax(logits))

                target_index = pt_index

                pt_cam = pytorch_heatmap(
                    model,
                    torch_input,
                    target_index
                )

                ort_cam = onnx_gradcam.generate_heatmap(
                    activations,
                    features,
                    target_index
                )

                metrics = compare_heatmaps(
                    pt_cam, ort_cam
                )

                # Original PyTorch service:
                # Returns PIL image first, URI second.
                pt_overlay, pt_uri = (
                    pt_gradcam.generate_heatmap_and_overlay(
                        torch_input,
                        image,
                        target_index
                    )
                )

                # ONNX service:
                # Returns URI first, PIL image second.
                ort_uri, ort_overlay = (
                    onnx_gradcam.generate_heatmap_and_overlay(
                        activations,
                        features,
                        image,
                        target_index
                    )
                )

                # Validate return types before conversion.
                if not isinstance(pt_overlay, Image.Image):
                    raise TypeError(
                        "PyTorch overlay is not a PIL image."
                    )

                if not isinstance(ort_overlay, Image.Image):
                    raise TypeError(
                        "ONNX overlay is not a PIL image."
                    )

                if not (
                    isinstance(pt_uri, str)
                    and pt_uri.startswith(
                        "data:image/jpeg;base64,"
                    )
                ):
                    raise ValueError(
                        "Invalid PyTorch image URI."
                    )

                if not (
                    isinstance(ort_uri, str)
                    and ort_uri.startswith(
                        "data:image/jpeg;base64,"
                    )
                ):
                    raise ValueError(
                        "Invalid ONNX image URI."
                    )

                pt_array = np.asarray(
                    pt_overlay, dtype=np.float32
                )

                ort_array = np.asarray(
                    ort_overlay, dtype=np.float32
                )

                if pt_array.shape != ort_array.shape:
                    raise ValueError(
                        "Overlay dimensions do not match."
                    )

                overlay_mae = float(
                    np.mean(np.abs(pt_array - ort_array))
                )

                same_prediction = pt_index == ort_index

                success = (
                    same_prediction
                    and metrics["max_error"] <= 0.01
                    and metrics["mean_error"] <= 0.002
                    and metrics["relative_error"] <= 0.01
                    and metrics["cosine_similarity"] >= 0.999
                    and overlay_mae <= 1.0
                )

                completed += 1
                passed += int(success)
                failed += int(not success)

                worst_max_error = max(
                    worst_max_error,
                    metrics["max_error"]
                )

                worst_mean_error = max(
                    worst_mean_error,
                    metrics["mean_error"]
                )

                worst_relative_error = max(
                    worst_relative_error,
                    metrics["relative_error"]
                )

                lowest_similarity = min(
                    lowest_similarity,
                    metrics["cosine_similarity"]
                )

                worst_overlay_mae = max(
                    worst_overlay_mae,
                    overlay_mae
                )

                status = "PASS" if success else "FAIL"

                print(
                    f"{path.name:22s} | "
                    f"{status} | "
                    f"Class match: {same_prediction} | "
                    f"CAM error: {metrics['max_error']:.6f} | "
                    f"Similarity: {metrics['cosine_similarity']:.6f} | "
                    f"Overlay MAE: {overlay_mae:.4f}"
                )

            except Exception as error:

                failed += 1

                # Prevent huge Base64 strings in terminal.
                message = str(error)

                if len(message) > 200:
                    message = message[:200] + "..."

                print(
                    f"ERROR: {path.name}: "
                    f"{type(error).__name__}: {message}"
                )

    print("\n" + "=" * 70)
    print("FINAL GRAD-CAM COMPARISON SUMMARY")
    print("=" * 70)

    print(f"Total images: {total}")
    print(f"Completed comparisons: {completed}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if completed > 0:

        print(
            f"Worst heatmap max error: "
            f"{worst_max_error:.8f}"
        )

        print(
            f"Worst heatmap mean error: "
            f"{worst_mean_error:.8f}"
        )

        print(
            f"Worst relative L2 error: "
            f"{worst_relative_error * 100:.6f}%"
        )

        print(
            f"Lowest cosine similarity: "
            f"{lowest_similarity:.8f}"
        )

        print(
            f"Worst overlay pixel MAE: "
            f"{worst_overlay_mae:.6f}"
        )

    else:
        print("No valid comparison metrics available.")

    expected_total = IMAGES_PER_CLASS * len(class_names)

    if (
        total == expected_total
        and passed == total
        and failed == 0
    ):
        print("\nGRAD-CAM COMPARISON PASSED")
    else:
        print("\nGRAD-CAM REQUIRES INVESTIGATION")

    print("\nOriginal model files remain unchanged.")


if __name__ == "__main__":
    main()
