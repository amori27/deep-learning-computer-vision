"""Object detection with torchvision's Faster R-CNN (COCO)."""

from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)

WEIGHTS = FasterRCNN_ResNet50_FPN_Weights.DEFAULT


class ObjectDetector:
    """Detects COCO objects in images with Faster R-CNN ResNet-50 FPN."""

    def __init__(self, model: str = "fasterrcnn", pretrained: bool = True):
        """Initialize the detector.

        Args:
            model: Detection model name. Only ``fasterrcnn`` is supported.
            pretrained: Load COCO weights (downloaded on first use).
        """
        if model != "fasterrcnn":
            raise ValueError(f"Unsupported detection model: {model}")
        self.model_name = model
        self.pretrained = pretrained
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: torch.nn.Module | None = None
        # Index 0 is "__background__"; detection labels index this list directly.
        self.class_names: list[str] = list(WEIGHTS.meta["categories"])

    def load_model(self) -> None:
        """Build the network and move it to the selected device."""
        if self.pretrained:
            model = fasterrcnn_resnet50_fpn(weights=WEIGHTS)
        else:
            model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        self.model = model.to(self.device)
        self.model.eval()

    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """Load an image as a 1x3xHxW float tensor in [0, 1]."""
        image = Image.open(image_path).convert("RGB")
        image_array = np.array(image)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).float() / 255.0
        return image_tensor.unsqueeze(0)

    def detect(
        self, image_path: str, confidence_threshold: float = 0.5
    ) -> list[dict[str, Any]]:
        """Detect objects above ``confidence_threshold`` in an image."""
        if self.model is None:
            self.load_model()
        assert self.model is not None

        image_tensor = self.preprocess_image(image_path).to(self.device)
        with torch.no_grad():
            predictions = self.model(image_tensor)[0]

        boxes = predictions["boxes"].cpu().numpy()
        scores = predictions["scores"].cpu().numpy()
        labels = predictions["labels"].cpu().numpy()

        return [
            {
                "bbox": box.tolist(),
                "confidence": float(score),
                "class": self.class_names[int(label)],
                "class_id": int(label),
            }
            for box, score, label in zip(boxes, scores, labels, strict=True)
            if score >= confidence_threshold
        ]

    def detect_batch(
        self, image_paths: list[str], confidence_threshold: float = 0.5
    ) -> list[list[dict[str, Any]]]:
        """Run detection on several images."""
        return [self.detect(path, confidence_threshold) for path in image_paths]


def draw_detections(image_path: str, detections: list[dict[str, Any]]) -> np.ndarray:
    """Draw detection boxes and labels on an image and return it (BGR)."""
    import cv2

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        label = f"{det['class']}: {det['confidence']:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )
    return image
