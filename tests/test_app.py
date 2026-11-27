import io
import json

import pytest

from vitalscan.app import create_app
from vitalscan.config import MODELS_DIR, SITE_DIR

SAMPLES = json.loads((MODELS_DIR / "samples.json").read_text())


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def test_index_has_forms_and_disclaimer(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"Educational project, not medical advice" in res.data
    for disease in ("heart", "kidney", "retinopathy"):
        assert f'id="form-{disease}"'.encode() in res.data


def test_predict_endpoint(client):
    sample = SAMPLES["heart"][0]
    res = client.post("/api/predict/heart", json={"features": sample["features"]})
    assert res.status_code == 200
    body = res.get_json()
    assert body["positive"] == bool(sample["label"])
    assert body["probability"] == pytest.approx(sample["prob"], abs=1e-3)


def test_predict_rejects_bad_input(client):
    assert client.post("/api/predict/heart", json={"features": [1, 2]}).status_code == 400
    bad = ["x"] * len(SAMPLES["heart"][0]["features"])
    assert client.post("/api/predict/heart", json={"features": bad}).status_code == 400
    assert client.post("/api/predict/liver", json={"features": []}).status_code == 404


def test_xray_endpoint(client):
    sample = SAMPLES["pneumonia"][0]
    data = {"image": (io.BytesIO((SITE_DIR / "samples" / sample["file"]).read_bytes()), "x.png")}
    res = client.post("/api/xray", data=data, content_type="multipart/form-data")
    assert res.status_code == 200
    assert res.get_json()["probability"] == pytest.approx(sample["prob"], abs=1e-3)

    data = {"image": (io.BytesIO(b"not an image"), "x.png")}
    res = client.post("/api/xray", data=data, content_type="multipart/form-data")
    assert res.status_code == 400
