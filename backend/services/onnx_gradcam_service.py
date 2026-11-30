
import base64
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


class OnnxGradCamService:
    """
    Analytical Grad-CAM for the trained ResNet50 classifier.

    Uses ONNX activations and classifier weights without
    requiring PyTorch or automatic differentiation.
    """

    def __init__(self, weights_path=None):

        if weights_path is None:
            weights_path = (
                Path(__file__).resolve().parents[1]
                / "saved_models"
                / "gradcam_weights.npz"
            )

        with np.load(
            weights_path, allow_pickle=False
        ) as weights:

            self.fc1_weight = np.asarray(
                weights["fc1_weight"],
                dtype=np.float32
            )

            self.fc2_weight = np.asarray(
                weights["fc2_weight"],
                dtype=np.float32
            )

        if self.fc1_weight.shape != (512, 2048):
            raise ValueError("Invalid FC1 weight shape.")

        if self.fc2_weight.shape != (4, 512):
            raise ValueError("Invalid FC2 weight shape.")

        if not (
            np.isfinite(self.fc1_weight).all()
            and np.isfinite(self.fc2_weight).all()
        ):
            raise ValueError("Invalid Grad-CAM weights.")

    def generate_heatmap(
        self,
        activations,
        features,
        target_class_index
    ):
        """
        Generate a normalized 7x7 Grad-CAM heatmap.
        """

        activations = np.asarray(
            activations, dtype=np.float32
        )

        features = np.asarray(
            features, dtype=np.float32
        )

        if activations.shape != (1, 2048, 7, 7):
            raise ValueError("Invalid activation shape.")

        if features.shape != (1, 512):
            raise ValueError("Invalid feature shape.")

        if not 0 <= target_class_index < 4:
            raise ValueError("Invalid target class index.")

        if not (
            np.isfinite(activations).all()
            and np.isfinite(features).all()
        ):
            raise ValueError("Non-finite model outputs.")

        # Remove batch dimension
        activation_map = activations[0]
        hidden_features = features[0]

        height, width = activation_map.shape[1:]

        # Derivative of ReLU
        relu_mask = (
            hidden_features > 0
        ).astype(np.float32)

        # Gradient through the final classifier
        hidden_gradient = (
            self.fc2_weight[target_class_index]
            * relu_mask
        )

        # Gradient through FC1 and global average pooling
        channel_weights = (
            hidden_gradient @ self.fc1_weight
        ) / (height * width)

        # Weighted sum of convolutional activations
        cam = np.sum(
            channel_weights[:, None, None]
            * activation_map,
            axis=0
        )

        # Retain positive contributions
        cam = np.maximum(cam, 0)

        # Normalize to the range [0, 1]
        cam_min = float(cam.min())
        cam_max = float(cam.max())

        if cam_max > cam_min:
            cam = (
                (cam - cam_min)
                / (cam_max - cam_min)
            )
        else:
            cam = np.zeros_like(cam)

        return cam.astype(np.float32)

    def generate_heatmap_and_overlay(
        self,
        activations,
        features,
        original_image,
        target_class_index,
        alpha=0.45
    ):
        """
        Generate a Grad-CAM overlay and base64 JPEG URI.

        Returns:
            (base64_image, overlay_pil)
        """

        try:

            cam = self.generate_heatmap(
                activations=activations,
                features=features,
                target_class_index=target_class_index
            )

            original_image = (
                original_image.convert("RGB").resize(
                    (224, 224),
                    Image.Resampling.BILINEAR
                )
            )

            original_array = np.asarray(
                original_image,
                dtype=np.uint8
            )

            # Resize heatmap to match original overlay
            cam = cv2.resize(
                cam,
                (224, 224),
                interpolation=cv2.INTER_LINEAR
            )

            cam_uint8 = np.uint8(255 * cam)

            # Apply JET colormap
            heatmap = cv2.applyColorMap(
                cam_uint8,
                cv2.COLORMAP_JET
            )

            heatmap = cv2.cvtColor(
                heatmap,
                cv2.COLOR_BGR2RGB
            )

            # Blend heatmap with original MRI
            overlay = np.uint8(
                alpha * heatmap
                + (1.0 - alpha) * original_array
            )

            overlay_pil = Image.fromarray(overlay)

            # Encode JPEG for API response
            buffer = io.BytesIO()

            overlay_pil.save(
                buffer,
                format="JPEG",
                quality=90
            )

            encoded = base64.b64encode(
                buffer.getvalue()
            ).decode("utf-8")

            image_uri = (
                "data:image/jpeg;base64," + encoded
            )

            return image_uri, overlay_pil

        except Exception as error:
            print(f"ONNX Grad-CAM error: {error}")
            return None, None
