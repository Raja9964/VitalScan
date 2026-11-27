import io
import json

import numpy as np
import pytest
from PIL import Image

from vitalscan.config import MODELS_DIR, SITE_DIR
from vitalscan.predict import Predictor, image_to_pixels

SAMPLES = json.loads((MODELS_DIR / "samples.json").read_text())


@pytest.fixture(scope="module")
def predictor():
    return Predictor()


@pytest.mark.parametrize("disease", ["heart", "kidney", "retinopathy"])
def test_tabular_predictions_match_training_run(predictor, disease):
    rows = [s["features"] for s in SAMPLES[disease]]
    probs = predictor.tabular(disease, rows)
    assert probs.shape == (len(rows),)
    np.testing.assert_allclose(probs, [s["prob"] for s in SAMPLES[disease]], atol=1e-4)
    assert [int(p >= 0.5) for p in probs] == [s["label"] for s in SAMPLES[disease]]


def test_missing_values_are_imputed(predictor):
    n = len(predictor.schema["kidney"]["features"])
    probs = predictor.tabular("kidney", [[None] * n, [np.nan] * n])
    assert probs.shape == (2,)
    assert np.all((probs >= 0) & (probs <= 1))


def test_xray_predictions_match_training_run(predictor):
    images = [image_to_pixels((SITE_DIR / "samples" / s["file"]).read_bytes())
              for s in SAMPLES["pneumonia"]]
    probs = predictor.xray(np.stack(images))
    assert probs.shape == (len(images),)
    np.testing.assert_allclose(probs, [s["prob"] for s in SAMPLES["pneumonia"]], atol=1e-4)


def test_any_image_is_converted_to_28x28_grey():
    buf = io.BytesIO()
    Image.new("RGB", (120, 90), (40, 80, 160)).save(buf, "PNG")
    pixels = image_to_pixels(buf.getvalue())
    assert pixels.shape == (28, 28)
    assert pixels.dtype == np.float32
