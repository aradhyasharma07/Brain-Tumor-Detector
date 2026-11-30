
import csv
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import onnxruntime as ort
from PIL import Image

from export_onnx import ResNet50ONNXWrapper
from models.resnet_model import build_resnet50_model
from utils.dataset_utils import get_transforms
from services.validation_service import MriValidationService


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"

TEST_DIR = Path(
    r"D:\SEM 5 all projects\Brain Tumor Dataset\Testing"
)

CHECKPOINT_PATH = MODEL_DIR / "resnet50_brain_tumor.pth"
ONNX_PATH = MODEL_DIR / "resnet50_brain_tumor.onnx"
METADATA_PATH = MODEL_DIR / "onnx_metadata.json"

CSV_PATH = BASE_DIR / "onnx_comparison_results.csv"

EXPECTED_PER_CLASS = 400
PROGRESS_INTERVAL = 25

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def preprocess_onnx(image, metadata):
    image = image.convert("RGB")
    image = image.resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = array.transpose(2, 0, 1)

    mean = np.array(
        metadata["mean"], dtype=np.float32
    ).reshape(3, 1, 1)

    std = np.array(
        metadata["std"], dtype=np.float32
    ).reshape(3, 1, 1)

    array = (array - mean) / std

    return np.ascontiguousarray(
        array[np.newaxis, ...],
        dtype=np.float32
    )


def softmax(logits):
    shifted = logits - np.max(
        logits, axis=1, keepdims=True
    )

    exp = np.exp(shifted)

    return exp / np.sum(
        exp, axis=1, keepdims=True
    )


def max_difference(a, b):
    return float(np.max(np.abs(a - b)))


def relative_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    return float(
        np.linalg.norm(a - b)
        / max(np.linalg.norm(a), 1e-12)
    )


def percentage(value, total):
    return 100.0 * value / total if total else 0.0


def new_stats():
    return {
        "completed": 0,
        "errors": 0,
        "matched": 0,
        "torch_correct": 0,
        "onnx_correct": 0,
        "ood_matched": 0,
        "domain_rejected": 0,
        "torch_ood_rejected": 0,
        "onnx_ood_rejected": 0,
        "torch_accepted": 0,
        "onnx_accepted": 0,
        "torch_accepted_correct": 0,
        "onnx_accepted_correct": 0,
        "acceptance_matched": 0,
        "numeric_passed": 0
    }


def main():
    start_time = time.perf_counter()

    print("=" * 70)
    print("NEUROSCAN AI - FULL DATASET COMPARISON")
    print("=" * 70)

    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)

    class_names = metadata["class_names"]

    if class_names != [
        "glioma", "meningioma", "pituitary", "notumor"
    ]:
        raise ValueError("Unexpected class order.")

    dataset = {}

    print("\nChecking dataset...")

    for actual_class in class_names:
        folder = TEST_DIR / actual_class

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        files = sorted(
            p for p in folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in VALID_EXTENSIONS
        )

        dataset[actual_class] = files

        print(f"{actual_class}: {len(files)} images")

        if len(files) != EXPECTED_PER_CLASS:
            raise ValueError(
                f"Expected {EXPECTED_PER_CLASS} images "
                f"in {actual_class}, found {len(files)}."
            )

    expected_total = sum(
        len(files) for files in dataset.values()
    )

    print(f"\nTotal dataset images: {expected_total}")

    print("\nLoading PyTorch model...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["class_names"] != class_names:
        raise ValueError("Checkpoint class mapping mismatch.")

    checkpoint_mapping = {
        int(k): v
        for k, v in checkpoint["idx_to_class"].items()
    }

    expected_mapping = dict(enumerate(class_names))

    if checkpoint_mapping != expected_mapping:
        raise ValueError("Checkpoint index mapping mismatch.")

    metadata_mapping = {
        int(k): v
        for k, v in metadata["idx_to_class"].items()
    }

    if metadata_mapping != expected_mapping:
        raise ValueError("ONNX metadata mapping mismatch.")

    model = build_resnet50_model(
        num_classes=len(class_names),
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

    _, torch_transform = get_transforms()

    print("Loading ONNX model...")

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"]
    )

    print("Both models loaded successfully.")

    stats = new_stats()

    per_class = {
        name: new_stats()
        for name in class_names
    }

    maxima = {
        "preprocessing": 0.0,
        "logits_absolute": 0.0,
        "logits_relative_l2": 0.0,
        "probabilities_absolute": 0.0,
        "features_absolute": 0.0,
        "features_relative_l2": 0.0,
        "activations_absolute": 0.0,
        "activations_relative_l2": 0.0,
        "confidence_difference_pp": 0.0,
        "feature_norm": 0.0,
        "max_logit": 0.0
    }

    mismatches = []
    errors = []
    attempted = 0

    fields = [
        "image",
        "actual_class",
        "pytorch_prediction",
        "onnx_prediction",
        "pytorch_confidence",
        "onnx_confidence",
        "prediction_match",
        "pytorch_correct",
        "onnx_correct",
        "domain_valid",
        "domain_reason",
        "pytorch_ood_valid",
        "onnx_ood_valid",
        "pytorch_ood_reason",
        "onnx_ood_reason",
        "pytorch_accepted",
        "onnx_accepted",
        "ood_match",
        "acceptance_match",
        "numeric_pass",
        *maxima.keys(),
        "error"
    ]

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fields
        )

        writer.writeheader()

        for actual_class in class_names:

            print("\n" + "-" * 70)
            print("TESTING CLASS:", actual_class.upper())
            print("-" * 70)

            class_stats = per_class[actual_class]

            for index, path in enumerate(
                dataset[actual_class], start=1
            ):

                attempted += 1

                try:
                    with Image.open(path) as img:
                        image = img.convert("RGB")

                    torch_input = torch_transform(
                        image
                    ).unsqueeze(0)

                    onnx_input = preprocess_onnx(
                        image, metadata
                    )

                    with torch.inference_mode():

                        pt_logits, pt_features, pt_activations = (
                            wrapper(torch_input)
                        )

                        pt_probs = torch.softmax(
                            pt_logits, dim=1
                        ).numpy()

                        pt_norm = float(
                            torch.norm(pt_features).item()
                        )

                        pt_max_logit = float(
                            pt_logits.max().item()
                        )

                    pt_logits = pt_logits.numpy()
                    pt_features = pt_features.numpy()
                    pt_activations = pt_activations.numpy()

                    ort_logits, ort_features, ort_activations = (
                        session.run(
                            [
                                "logits",
                                "features",
                                "activations"
                            ],
                            {"input": onnx_input}
                        )
                    )

                    ort_probs = softmax(ort_logits)

                    arrays = [
                        pt_logits,
                        pt_features,
                        pt_activations,
                        pt_probs,
                        ort_logits,
                        ort_features,
                        ort_activations,
                        ort_probs
                    ]

                    if not all(
                        np.isfinite(a).all()
                        for a in arrays
                    ):
                        raise ValueError(
                            "Non-finite model output."
                        )

                    ort_norm = float(
                        np.linalg.norm(ort_features)
                    )

                    ort_max_logit = float(
                        np.max(ort_logits)
                    )

                    pt_idx = int(np.argmax(pt_probs))
                    ort_idx = int(np.argmax(ort_probs))

                    pt_class = class_names[pt_idx]
                    ort_class = class_names[ort_idx]

                    pt_conf = float(pt_probs[0, pt_idx])
                    ort_conf = float(ort_probs[0, ort_idx])

                    domain_valid, domain_reason = (
                        MriValidationService
                        .validate_domain_properties(image)
                    )

                    pt_ood, pt_ood_reason = (
                        MriValidationService
                        .validate_deep_features(
                            pt_norm, pt_max_logit
                        )
                    )

                    ort_ood, ort_ood_reason = (
                        MriValidationService
                        .validate_deep_features(
                            ort_norm, ort_max_logit
                        )
                    )

                    pt_accepted = bool(
                        domain_valid and pt_ood
                    )

                    ort_accepted = bool(
                        domain_valid and ort_ood
                    )

                    differences = {
                        "preprocessing": max_difference(
                            torch_input.numpy(),
                            onnx_input
                        ),
                        "logits_absolute": max_difference(
                            pt_logits, ort_logits
                        ),
                        "logits_relative_l2": relative_l2(
                            pt_logits, ort_logits
                        ),
                        "probabilities_absolute": max_difference(
                            pt_probs, ort_probs
                        ),
                        "features_absolute": max_difference(
                            pt_features, ort_features
                        ),
                        "features_relative_l2": relative_l2(
                            pt_features, ort_features
                        ),
                        "activations_absolute": max_difference(
                            pt_activations, ort_activations
                        ),
                        "activations_relative_l2": relative_l2(
                            pt_activations, ort_activations
                        ),
                        "confidence_difference_pp": (
                            abs(pt_conf - ort_conf) * 100
                        ),
                        "feature_norm": abs(
                            pt_norm - ort_norm
                        ),
                        "max_logit": abs(
                            pt_max_logit - ort_max_logit
                        )
                    }

                    for key, value in differences.items():
                        maxima[key] = max(
                            maxima[key], value
                        )

                    same_prediction = pt_idx == ort_idx
                    same_ood = pt_ood == ort_ood

                    same_acceptance = (
                        pt_accepted == ort_accepted
                    )

                    pt_correct = pt_class == actual_class
                    ort_correct = ort_class == actual_class

                    # Engineering tolerances for FP32
                    # runtime equivalence, not clinical criteria.
                    numeric_ok = (
                        differences["preprocessing"] <= 1e-6
                        and differences["logits_absolute"] <= 1e-3
                        and differences["probabilities_absolute"] <= 1e-5
                        and differences["features_relative_l2"] <= 1e-3
                        and differences["activations_relative_l2"] <= 1e-3
                    )

                    increments = {
                        "completed": 1,
                        "matched": int(same_prediction),
                        "torch_correct": int(pt_correct),
                        "onnx_correct": int(ort_correct),
                        "ood_matched": int(same_ood),
                        "domain_rejected": int(not domain_valid),
                        "torch_ood_rejected": int(not pt_ood),
                        "onnx_ood_rejected": int(not ort_ood),
                        "torch_accepted": int(pt_accepted),
                        "onnx_accepted": int(ort_accepted),
                        "torch_accepted_correct": int(
                            pt_accepted and pt_correct
                        ),
                        "onnx_accepted_correct": int(
                            ort_accepted and ort_correct
                        ),
                        "acceptance_matched": int(
                            same_acceptance
                        ),
                        "numeric_passed": int(numeric_ok)
                    }

                    for key, value in increments.items():
                        stats[key] += value
                        class_stats[key] += value

                    if not (
                        same_prediction
                        and same_ood
                        and same_acceptance
                        and numeric_ok
                    ):
                        mismatches.append({
                            "image": path.name,
                            "actual": actual_class,
                            "pytorch": pt_class,
                            "onnx": ort_class,
                            "prediction_match": same_prediction,
                            "ood_match": same_ood,
                            "acceptance_match": same_acceptance,
                            "numeric_pass": numeric_ok
                        })

                    writer.writerow({
                        "image": path.name,
                        "actual_class": actual_class,
                        "pytorch_prediction": pt_class,
                        "onnx_prediction": ort_class,
                        "pytorch_confidence": pt_conf,
                        "onnx_confidence": ort_conf,
                        "prediction_match": same_prediction,
                        "pytorch_correct": pt_correct,
                        "onnx_correct": ort_correct,
                        "domain_valid": domain_valid,
                        "domain_reason": domain_reason,
                        "pytorch_ood_valid": pt_ood,
                        "onnx_ood_valid": ort_ood,
                        "pytorch_ood_reason": pt_ood_reason,
                        "onnx_ood_reason": ort_ood_reason,
                        "pytorch_accepted": pt_accepted,
                        "onnx_accepted": ort_accepted,
                        "ood_match": same_ood,
                        "acceptance_match": same_acceptance,
                        "numeric_pass": numeric_ok,
                        **differences,
                        "error": ""
                    })

                except Exception as error:

                    stats["errors"] += 1
                    class_stats["errors"] += 1

                    message = str(error)[:200]

                    errors.append(
                        (actual_class, path.name, message)
                    )

                    writer.writerow({
                        "image": path.name,
                        "actual_class": actual_class,
                        "error": message
                    })

                    print(
                        f"ERROR: {path.name}: {message}",
                        flush=True
                    )

                if (
                    index % PROGRESS_INTERVAL == 0
                    or index == len(dataset[actual_class])
                ):

                    csv_file.flush()

                    elapsed = (
                        time.perf_counter() - start_time
                    )

                    print(
                        f"{actual_class}: "
                        f"{index}/{len(dataset[actual_class])} "
                        f"| Overall: {attempted}/{expected_total} "
                        f"| Matches: {stats['matched']}/"
                        f"{stats['completed']} "
                        f"| Errors: {stats['errors']} "
                        f"| Elapsed: {elapsed / 60:.1f} min",
                        flush=True
                    )

            print(
                f"\n{actual_class.upper()} COMPLETED"
            )

            print(
                "PyTorch raw accuracy: "
                f"{percentage(class_stats['torch_correct'], class_stats['completed']):.2f}%"
            )

            print(
                "ONNX raw accuracy: "
                f"{percentage(class_stats['onnx_correct'], class_stats['completed']):.2f}%"
            )

    completed = stats["completed"]

    print("\n" + "=" * 70)
    print("FINAL FULL DATASET COMPARISON SUMMARY")
    print("=" * 70)

    print(f"Expected images: {expected_total}")
    print(f"Attempted images: {attempted}")
    print(f"Completed comparisons: {completed}")
    print(f"Processing errors: {stats['errors']}")

    print(
        f"\nPrediction agreement: "
        f"{stats['matched']}/{completed} "
        f"({percentage(stats['matched'], completed):.4f}%)"
    )

    print(
        f"PyTorch raw accuracy: "
        f"{percentage(stats['torch_correct'], completed):.4f}% "
        f"({stats['torch_correct']}/{completed})"
    )

    print(
        f"ONNX raw accuracy: "
        f"{percentage(stats['onnx_correct'], completed):.4f}% "
        f"({stats['onnx_correct']}/{completed})"
    )

    print(
        f"Numerical tests passed: "
        f"{stats['numeric_passed']}/{completed}"
    )

    print("\nVALIDATION RESULTS")

    print(
        f"Domain rejected: {stats['domain_rejected']}"
    )

    print(
        f"PyTorch deep-feature rejected: "
        f"{stats['torch_ood_rejected']}"
    )

    print(
        f"ONNX deep-feature rejected: "
        f"{stats['onnx_ood_rejected']}"
    )

    print(
        f"OOD decision agreement: "
        f"{stats['ood_matched']}/{completed}"
    )

    print(
        f"Combined acceptance agreement: "
        f"{stats['acceptance_matched']}/{completed}"
    )

    for engine in ("torch", "onnx"):

        accepted = stats[f"{engine}_accepted"]
        correct = stats[f"{engine}_accepted_correct"]

        print(
            f"{engine.upper()} accepted images: "
            f"{accepted}/{completed}"
        )

        if accepted:
            print(
                f"{engine.upper()} accepted-image accuracy: "
                f"{percentage(correct, accepted):.4f}%"
            )
        else:
            print(
                f"{engine.upper()} accepted-image accuracy: N/A"
            )

    print("\nPER-CLASS RAW ACCURACY")

    for name, result in per_class.items():

        count = result["completed"]

        print(
            f"{name:12s} | "
            f"PyTorch: "
            f"{percentage(result['torch_correct'], count):.2f}% "
            f"| ONNX: "
            f"{percentage(result['onnx_correct'], count):.2f}% "
            f"| Agreement: {result['matched']}/{count} "
            f"| Errors: {result['errors']}"
        )

    print("\nMAXIMUM NUMERICAL DIFFERENCES")

    for key, value in maxima.items():
        print(f"{key:30s}: {value:.10f}")

    print(f"\nComparison issues: {len(mismatches)}")

    for mismatch in mismatches[:20]:
        print(mismatch)

    if len(mismatches) > 20:
        print("Additional issues are recorded in CSV.")

    if errors:
        print("\nPROCESSING ERRORS (first 10):")

        for error in errors[:10]:
            print(error)

    passed = (
        completed == expected_total
        and stats["errors"] == 0
        and stats["matched"] == completed
        and stats["ood_matched"] == completed
        and stats["acceptance_matched"] == completed
        and stats["numeric_passed"] == completed
    )

    print("\n" + "=" * 70)

    if passed:
        print("FULL DATASET COMPARISON PASSED")
    else:
        print("FULL DATASET COMPARISON REQUIRES INVESTIGATION")

    elapsed = time.perf_counter() - start_time

    print(f"Total time: {elapsed / 60:.2f} minutes")
    print(f"CSV results saved to: {CSV_PATH}")
    print("Original model files remain unchanged.")
    print("=" * 70)


if __name__ == "__main__":
    main()
