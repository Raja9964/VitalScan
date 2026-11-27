"""Minimal Flask front end. Run: python -m vitalscan.app"""
import json

from flask import Flask, jsonify, render_template, request

from .config import MODELS_DIR
from .predict import Predictor, image_to_pixels


def result(prob, info):
    positive = bool(prob >= 0.5)
    return {"probability": round(float(prob), 4), "positive": positive,
            "message": info["positive"] if positive else info["negative"]}


def create_app(models_dir=MODELS_DIR):
    app = Flask(__name__)
    predictor = Predictor(models_dir)
    samples = json.loads((models_dir / "samples.json").read_text())
    xray_info = {"positive": "Pneumonia likely", "negative": "No pneumonia detected"}

    @app.get("/")
    def index():
        return render_template("index.html", schema=predictor.schema, samples=samples)

    @app.post("/api/predict/<disease>")
    def predict(disease):
        if disease not in predictor.schema:
            return jsonify(error="unknown disease"), 404
        features = (request.get_json(silent=True) or {}).get("features")
        n = len(predictor.schema[disease]["features"])
        if not isinstance(features, list) or len(features) != n:
            return jsonify(error=f"expected {n} features"), 400
        try:
            prob = predictor.tabular(disease, [features])[0]
        except (TypeError, ValueError):
            return jsonify(error="features must be numbers"), 400
        return jsonify(result(prob, predictor.schema[disease]))

    @app.post("/api/xray")
    def xray():
        upload = request.files.get("image")
        if upload is None:
            return jsonify(error="no image uploaded"), 400
        try:
            pixels = image_to_pixels(upload.read())
        except OSError:
            return jsonify(error="could not read that image"), 400
        return jsonify(result(predictor.xray(pixels)[0], xray_info))

    return app


if __name__ == "__main__":
    create_app().run(port=5000)
