"""ONNX inference used by the Flask app and the tests (no TensorFlow or sklearn needed)."""
import io
import json

import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import MODELS_DIR, TABULAR

DISEASES = (*TABULAR, "pneumonia")


class Predictor:
    def __init__(self, models_dir=MODELS_DIR):
        self.sessions = {
            d: ort.InferenceSession(str(models_dir / f"{d}.onnx"),
                                    providers=["CPUExecutionProvider"])
            for d in DISEASES
        }
        self.schema = json.loads((models_dir / "schema.json").read_text())

    def tabular(self, disease, rows):
        """rows: list of feature lists (None/NaN allowed). Returns P(disease) per row."""
        X = np.array(rows, dtype=np.float32).reshape(-1, len(self.schema[disease]["features"]))
        return self.sessions[disease].run(None, {"features": X})[1][:, 1]

    def xray(self, images):
        """images: array of raw 28x28 grey pixels in 0-255. Returns P(pneumonia) per image."""
        x = np.asarray(images, np.float32).reshape(-1, 28, 28, 1)
        sess = self.sessions["pneumonia"]
        return sess.run(None, {sess.get_inputs()[0].name: x})[0].ravel()


def image_to_pixels(data):
    img = Image.open(io.BytesIO(data)).convert("L")
    if img.size != (28, 28):
        img = img.resize((28, 28), Image.BILINEAR)
    return np.asarray(img, np.float32)
