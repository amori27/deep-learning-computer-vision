"""Image classification with torchvision models pre-trained on ImageNet."""

from collections.abc import Callable
from typing import Any

import torch
import torchvision
from PIL import Image
from torchvision import transforms

MODELS: dict[str, tuple[Callable[..., torch.nn.Module], Any]] = {
    "resnet50": (
        torchvision.models.resnet50,
        torchvision.models.ResNet50_Weights.DEFAULT,
    ),
    "vgg16": (torchvision.models.vgg16, torchvision.models.VGG16_Weights.DEFAULT),
    "efficientnet": (
        torchvision.models.efficientnet_b0,
        torchvision.models.EfficientNet_B0_Weights.DEFAULT,
    ),
}


def _model_spec(model_name: str) -> tuple[Callable[..., torch.nn.Module], Any]:
    if model_name not in MODELS:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from: {', '.join(MODELS)}"
        )
    return MODELS[model_name]


def _build_model(model_name: str, pretrained: bool) -> torch.nn.Module:
    builder, weights = _model_spec(model_name)
    return builder(weights=weights if pretrained else None)


IMAGENET_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def load_image_tensor(image_path: str) -> torch.Tensor:
    """Load an image and return a normalized 1x3x224x224 tensor."""
    image = Image.open(image_path).convert("RGB")
    tensor: torch.Tensor = IMAGENET_TRANSFORM(image)
    return tensor.unsqueeze(0)


class ImageClassifier:
    """Classifies images with ResNet-50, VGG-16 or EfficientNet-B0."""

    def __init__(self, model_name: str = "resnet50", pretrained: bool = True):
        """Initialize the classifier.

        Args:
            model_name: One of ``resnet50``, ``vgg16`` or ``efficientnet``.
            pretrained: Load ImageNet weights (downloaded on first use).
        """
        _, weights = _model_spec(model_name)
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: torch.nn.Module | None = None
        self.class_names: list[str] = list(weights.meta["categories"])

    def load_model(self) -> None:
        """Build the network and move it to the selected device."""
        model = _build_model(self.model_name, self.pretrained)
        self.model = model.to(self.device)
        self.model.eval()

    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """Load and normalize an image for the network."""
        return load_image_tensor(image_path)

    def predict(self, image_path: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Return the ``top_k`` (label, probability) pairs for an image."""
        if self.model is None:
            self.load_model()
        assert self.model is not None

        image_tensor = self.preprocess_image(image_path).to(self.device)
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

        top_probs, top_indices = torch.topk(probabilities, top_k)
        return [
            (self.class_names[int(idx)], float(prob))
            for prob, idx in zip(top_probs, top_indices, strict=True)
        ]

    def classify_batch(
        self, image_paths: list[str], top_k: int = 5
    ) -> list[list[tuple[str, float]]]:
        """Classify several images."""
        return [self.predict(path, top_k) for path in image_paths]


class FeatureExtractor:
    """Extracts the penultimate-layer embedding of a ResNet-50."""

    def __init__(self, model_name: str = "resnet50", pretrained: bool = True):
        if model_name != "resnet50":
            raise ValueError("FeatureExtractor currently supports only 'resnet50'")
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: torch.nn.Module | None = None

    def load_model(self) -> None:
        """Build the backbone with the classification head removed."""
        model = _build_model(self.model_name, self.pretrained)
        model.fc = torch.nn.Identity()  # type: ignore[assignment]
        self.model = model.to(self.device)
        self.model.eval()

    def extract(self, image_path: str) -> list[float]:
        """Return the 2048-dimensional feature vector of an image."""
        if self.model is None:
            self.load_model()
        assert self.model is not None

        image_tensor = load_image_tensor(image_path).to(self.device)
        with torch.no_grad():
            features = self.model(image_tensor)
        result: list[float] = features.cpu().numpy()[0].tolist()
        return result
