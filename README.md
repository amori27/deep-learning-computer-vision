# Deep Learning & Computer Vision

Image classification (ResNet-50, VGG-16, EfficientNet-B0) and object detection
(Faster R-CNN) built on PyTorch/torchvision with pre-trained weights.

## Install

On a CPU-only machine install the CPU wheels first to avoid downloading CUDA:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest tests/ -q
```

Pre-trained weights are downloaded by torchvision the first time a model is
loaded. The tests use randomly initialized models and need no downloads.

## Usage

```python
from src.classifier import ImageClassifier

classifier = ImageClassifier(model_name="resnet50")
print(classifier.predict("image.jpg", top_k=3))   # [("tabby", 0.71), ...]
```

```python
import cv2
from src.detector import ObjectDetector, draw_detections

detector = ObjectDetector()
detections = detector.detect("scene.jpg", confidence_threshold=0.6)
cv2.imwrite("scene_boxes.jpg", draw_detections("scene.jpg", detections))
```

## License

MIT
