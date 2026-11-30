
import io
import json
import os
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np
import onnxruntime as ort
from PIL import Image

from services.validation_service import MriValidationService
from services.onnx_gradcam_service import OnnxGradCamService


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "saved_models"


CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary Tumor",
    "notumor": "No Tumor Detected",
}


CANONICAL_CLASS_ORDER: List[str] = [
    "glioma",
    "meningioma",
    "pituitary",
    "notumor"
]


class OnnxInferenceService:
    """
    ONNX Runtime based ResNet50 inference service.

    Supports MRI validation, deep-feature OOD screening,
    classification probabilities and analytical Grad-CAM
    without importing PyTorch or Torchvision.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        gradcam_weights_path: Optional[str] = None
    ):

        self.model_path = Path(
            model_path
            or MODEL_DIR / "resnet50_brain_tumor.onnx"
        )

        self.metadata_path = Path(
            metadata_path
            or MODEL_DIR / "onnx_metadata.json"
        )

        self.gradcam_weights_path = Path(
            gradcam_weights_path
            or MODEL_DIR / "gradcam_weights.npz"
        )

        for path in (
            self.model_path,
            self.metadata_path,
            self.gradcam_weights_path
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required ONNX artifact not found: {path}"
                )

        # Load exported model metadata
        with open(
            self.metadata_path,
            encoding="utf-8"
        ) as file:
            self.metadata = json.load(file)

        self.class_names = self.metadata["class_names"]

        self.idx_to_class = {
            int(k): v
            for k, v in self.metadata["idx_to_class"].items()
        }

        self.num_classes = len(self.class_names)

        if self.class_names != CANONICAL_CLASS_ORDER:
            raise ValueError("Unexpected ONNX class order.")

        if self.idx_to_class != dict(
            enumerate(self.class_names)
        ):
            raise ValueError("Invalid ONNX class mapping.")

        if self.metadata["input_shape"] != [1, 3, 224, 224]:
            raise ValueError("Unexpected ONNX input shape.")

        if self.metadata["input_dtype"] != "float32":
            raise ValueError("Unexpected ONNX input dtype.")

        if self.metadata["color_mode"] != "RGB":
            raise ValueError("Unexpected ONNX color mode.")

        self.input_name = self.metadata["input_name"]

        self.mean = np.asarray(
            self.metadata["mean"],
            dtype=np.float32
        ).reshape(3, 1, 1)

        self.std = np.asarray(
            self.metadata["std"],
            dtype=np.float32
        ).reshape(3, 1, 1)

        if not np.array_equal(
            self.mean.ravel(),
            np.asarray(
                [0.485, 0.456, 0.406],
                dtype=np.float32
            )
        ):
            raise ValueError("Unexpected normalization mean.")

        if not np.array_equal(
            self.std.ravel(),
            np.asarray(
                [0.229, 0.224, 0.225],
                dtype=np.float32
            )
        ):
            raise ValueError("Unexpected normalization std.")

        # Configure CPU execution for limited-memory deployment
        session_options = ort.SessionOptions()

        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1

        session_options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        session_options.enable_cpu_mem_arena = False
        session_options.enable_mem_pattern = False

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"]
        )

        # Verify runtime input and output contracts
        inputs = self.session.get_inputs()

        if len(inputs) != 1:
            raise ValueError("Unexpected ONNX input count.")

        model_input = inputs[0]

        if model_input.name != self.input_name:
            raise ValueError("ONNX input name mismatch.")

        if model_input.shape != [1, 3, 224, 224]:
            raise ValueError("ONNX runtime input shape mismatch.")

        if model_input.type != "tensor(float)":
            raise ValueError("ONNX runtime input type mismatch.")

        output_shapes = {
            output.name: output.shape
            for output in self.session.get_outputs()
        }

        expected_outputs = {
            "logits": [1, 4],
            "features": [1, 512],
            "activations": [1, 2048, 7, 7]
        }

        if output_shapes != expected_outputs:
            raise ValueError(
                f"Unexpected ONNX outputs: {output_shapes}"
            )

        # Initialize analytical Grad-CAM
        self.gradcam_service = OnnxGradCamService(
            weights_path=self.gradcam_weights_path
        )

        print("ONNX inference service initialized.")
        print("Execution provider: CPUExecutionProvider")

    def preprocess(
        self,
        image: Image.Image
    ) -> np.ndarray:

        image = image.convert("RGB")

        image = image.resize(
            (224, 224),
            Image.Resampling.BILINEAR
        )

        array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        array = array.transpose(2, 0, 1)

        array = (array - self.mean) / self.std

        return np.ascontiguousarray(
            array[np.newaxis, ...],
            dtype=np.float32
        )

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:

        shifted = logits - np.max(
            logits,
            axis=1,
            keepdims=True
        )

        exp = np.exp(shifted)

        return exp / np.sum(
            exp,
            axis=1,
            keepdims=True
        )

    def predict_pil(
        self,
        image: Image.Image,
        validate: bool = True,
        include_gradcam: bool = True
    ) -> Dict[str, Any]:

        # Preserve existing MRI domain validation
        if validate:

            is_valid, domain_error = (
                MriValidationService
                .validate_domain_properties(image)
            )

            if not is_valid:
                raise ValueError(domain_error)

        image_rgb = image.convert("RGB")

        input_tensor = self.preprocess(image_rgb)

        # Request activation maps only when Grad-CAM is needed
        output_names = ["logits", "features"]

        if include_gradcam:
            output_names.append("activations")

        outputs = self.session.run(
            output_names,
            {self.input_name: input_tensor}
        )

        logits = outputs[0]
        features = outputs[1]

        activations = (
            outputs[2] if include_gradcam else None
        )

        if not all(
            np.isfinite(output).all()
            for output in outputs
        ):
            raise RuntimeError(
                "ONNX model returned non-finite outputs."
            )

        # Preserve original deep-feature OOD screening
        feature_norm = float(
            np.linalg.norm(features)
        )

        max_logit = float(
            np.max(logits)
        )

        if validate:

            ood_valid, ood_error = (
                MriValidationService.validate_deep_features(
                    feature_norm,
                    max_logit
                )
            )

            if not ood_valid:
                raise ValueError(ood_error)

        # Calculate classification probabilities
        probabilities = self.softmax(logits)[0]

        prob_values = probabilities.tolist()

        predicted_idx = int(
            np.argmax(probabilities)
        )

        predicted_class = self.idx_to_class[
            predicted_idx
        ]

        confidence = float(
            prob_values[predicted_idx]
        )

        all_probabilities = {
            self.idx_to_class[i]: float(prob_values[i])
            for i in range(self.num_classes)
        }

        # Preserve original class score structure
        class_scores = [
            {
                "class_name": cls,
                "display_name": CLASS_DISPLAY_NAMES.get(
                    cls,
                    cls.capitalize()
                ),
                "score": float(
                    all_probabilities.get(cls, 0.0)
                ),
                "percentage": round(
                    float(
                        all_probabilities.get(cls, 0.0)
                    ) * 100,
                    2
                ),
                "is_highest": cls == predicted_class
            }
            for cls in CANONICAL_CLASS_ORDER
            if cls in all_probabilities
        ]

        overlay_pil = None
        gradcam_image = None

        # Generate analytical Grad-CAM without autograd
        if include_gradcam:

            gradcam_image, overlay_pil = (
                self.gradcam_service
                .generate_heatmap_and_overlay(
                    activations=activations,
                    features=features,
                    original_image=image_rgb,
                    target_class_index=predicted_idx
                )
            )

        # Preserve original inference response contract
        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "class_index": predicted_idx,
            "probabilities": all_probabilities,
            "class_scores": class_scores,
            "gradcam_image": gradcam_image,
            "gradcam_overlay_pil": overlay_pil,
            "feature_norm": feature_norm,
            "max_logit": max_logit
        }

    def predict_image(
        self,
        image_path: str,
        validate: bool = True,
        include_gradcam: bool = True
    ) -> Dict[str, Any]:

        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"Input image not found at path: {image_path}"
            )

        with open(image_path, "rb") as file:
            image_bytes = file.read()

        return self.predict_bytes(
            image_bytes,
            filename=os.path.basename(image_path),
            validate=validate,
            include_gradcam=include_gradcam
        )

    def predict_bytes(
        self,
        image_bytes: bytes,
        filename: Optional[str] = None,
        validate: bool = True,
        include_gradcam: bool = True
    ) -> Dict[str, Any]:

        if validate:

            is_valid, error_msg, pil_img = (
                MriValidationService.validate_upload(
                    image_bytes,
                    filename=filename
                )
            )

            if not is_valid:
                raise ValueError(error_msg)

            return self.predict_pil(
                pil_img,
                validate=True,
                include_gradcam=include_gradcam
            )

        with Image.open(
            io.BytesIO(image_bytes)
        ) as image:

            return self.predict_pil(
                image,
                validate=False,
                include_gradcam=include_gradcam
            )
