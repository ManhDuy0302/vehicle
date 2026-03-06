import time
from io import BytesIO

import torch
from torchvision import transforms
from PIL import Image

from sources.models.brand_config import BrandConfig


class BrandRecognizer:
    def __init__(self):
        super().__init__()
        self.config = BrandConfig()

        # device resolution
        if isinstance(self.config.DEVICE, str) and self.config.DEVICE.lower() == "cpu":
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(self.config.WEIGHT, map_location=self.device, weights_only=False)
        self.model = checkpoint["model"]
        self.model.eval()

        self.class_names = checkpoint.get("class_names", [])
        transform_info = checkpoint.get("transform_info", {}) or {}

        image_size = transform_info.get("image_size", 224)
        mean = transform_info.get("normalize_mean", [0.485, 0.456, 0.406])
        std = transform_info.get("normalize_std", [0.229, 0.224, 0.225])

        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def _predict_pil(self, img: Image.Image):
        """Core prediction logic với PIL Image"""
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        start = time.time()
        with torch.no_grad():
            output = self.model(tensor)
            prob = torch.softmax(output, dim=1)
            conf, pred = torch.max(prob, 1)

        infer_ms = (time.time() - start) * 1000.0
        conf_f = float(conf.item())
        pred_idx = int(pred.item())

        label = self.class_names[pred_idx] if 0 <= pred_idx < len(self.class_names) else ""
        threshold = float(self.config.THRESHOLD) if self.config.THRESHOLD is not None else 0.0
        if conf_f < threshold:
            label = self.config.UNKNOWN_LABEL or "unknow"

        return {
            "brand": label,
            "confidence": conf_f,
            "threshold": threshold,
            "infer_ms": float(infer_ms),
        }

    def predict(self, image):
        """Predict từ numpy array (BGR từ cv2)"""
        import cv2
        # Convert BGR (cv2) to RGB
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        return self._predict_pil(img)

    def predict_bytes(self, image_bytes: bytes):
        """Predict từ bytes"""
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        return self._predict_pil(img)

