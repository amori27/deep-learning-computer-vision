import numpy as np
import pytest
import torch
from PIL import Image

from src.classifier import FeatureExtractor, ImageClassifier
from src.detector import ObjectDetector, draw_detections


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "img.png"
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)).save(path)
    return str(path)


def test_classifier_uses_imagenet_labels():
    clf = ImageClassifier(pretrained=False)
    assert len(clf.class_names) == 1000
    assert clf.class_names[0] == "tench"


def test_unknown_classifier_model():
    with pytest.raises(ValueError):
        ImageClassifier("alexnet")


def test_preprocess_shape(image_path):
    tensor = ImageClassifier(pretrained=False).preprocess_image(image_path)
    assert tensor.shape == (1, 3, 224, 224)


def test_predict_returns_sorted_probabilities(image_path):
    torch.manual_seed(0)
    clf = ImageClassifier(pretrained=False)
    results = clf.predict(image_path, top_k=3)

    assert len(results) == 3
    probs = [p for _, p in results]
    assert probs == sorted(probs, reverse=True)
    assert all(0 <= p <= 1 for p in probs)
    assert all(label in clf.class_names for label, _ in results)
    assert len(clf.classify_batch([image_path, image_path], top_k=1)) == 2


def test_feature_extractor(image_path):
    features = FeatureExtractor(pretrained=False).extract(image_path)
    assert len(features) == 2048


def test_feature_extractor_rejects_other_models():
    with pytest.raises(ValueError):
        FeatureExtractor("vgg16")


class FakeDetectionModel(torch.nn.Module):
    def forward(self, images):
        return [
            {
                "boxes": torch.tensor([[10.0, 20.0, 50.0, 80.0], [0.0, 0.0, 5.0, 5.0]]),
                "scores": torch.tensor([0.9, 0.2]),
                "labels": torch.tensor([1, 3]),
            }
        ]


def test_detect_maps_coco_labels_and_filters(image_path):
    detector = ObjectDetector(pretrained=False)
    detector.model = FakeDetectionModel()

    detections = detector.detect(image_path, confidence_threshold=0.5)
    assert detections == [
        {
            "bbox": [10.0, 20.0, 50.0, 80.0],
            "confidence": pytest.approx(0.9),
            "class": "person",
            "class_id": 1,
        }
    ]
    assert len(detector.detect_batch([image_path], confidence_threshold=0.1)[0]) == 2


def test_detector_runs_real_model(image_path):
    detector = ObjectDetector(pretrained=False)
    detector.load_model()
    assert isinstance(detector.detect(image_path, confidence_threshold=0.99), list)


def test_unknown_detector_model():
    with pytest.raises(ValueError):
        ObjectDetector("yolov8")


def test_draw_detections(image_path):
    detections = [{"bbox": [10, 10, 60, 60], "confidence": 0.8, "class": "cat"}]
    image = draw_detections(image_path, detections)
    assert image.shape == (300, 400, 3)
    assert (image[10, 10:60] == [0, 255, 0]).all()


def test_draw_detections_missing_file(tmp_path):
    with pytest.raises(ValueError):
        draw_detections(str(tmp_path / "missing.png"), [])
