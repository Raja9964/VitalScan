"""MobileNetV2 transfer learning on PneumoniaMNIST, exported to ONNX.

Run: python -m vitalscan.xray
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import tensorflow as tf  # noqa: E402
import tf2onnx  # noqa: E402
from keras import layers  # noqa: E402
from PIL import Image  # noqa: E402

from .config import MODELS_DIR, SEED, SITE_DIR  # noqa: E402
from .data import load_pneumonia  # noqa: E402
from .train import save_confusion, scores, update_json  # noqa: E402

SIZE, ALPHA, EPOCHS, BATCH = 96, 0.35, 5, 64


def build_model():
    # takes raw 28x28 grey pixels (0-255); resizing, RGB and scaling happen inside
    image = keras.Input((28, 28, 1), name="image")
    x = layers.Resizing(SIZE, SIZE)(image)
    x = layers.Concatenate()([x, x, x])
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)
    base = keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), alpha=ALPHA,
                                          include_top=False, weights="imagenet")
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    prob = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(image, prob, name="vitalscan_xray")


def split(data, name):
    return data[f"{name}_images"][..., None].astype(np.float32), data[f"{name}_labels"].ravel()


def export_onnx(model, path):
    spec = (tf.TensorSpec((None, 28, 28, 1), tf.float32, name="image"),)

    @tf.function(input_signature=spec)
    def serve(image):
        return model(image, training=False)

    tf2onnx.convert.from_function(serve, input_signature=spec, opset=17, output_path=str(path))


def onnx_proba(path, images):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: images})[0].ravel()


def main():
    keras.utils.set_random_seed(SEED)
    data = load_pneumonia()
    x_tr, y_tr = split(data, "train")
    x_val, y_val = split(data, "val")
    x_te, y_te = split(data, "test")

    model = build_model()
    trainer = keras.Sequential([keras.Input((28, 28, 1)), layers.RandomFlip("horizontal"),
                                layers.RandomRotation(0.05), model])
    trainer.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                    metrics=["accuracy"])
    # roughly 3 pneumonia images per normal one, so weight the classes
    weights = {0: len(y_tr) / (2 * (y_tr == 0).sum()), 1: len(y_tr) / (2 * (y_tr == 1).sum())}
    trainer.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=EPOCHS, batch_size=BATCH,
                class_weight=weights, verbose=2)

    keras_prob = model.predict(x_te, batch_size=256, verbose=0).ravel()
    path = MODELS_DIR / "pneumonia.onnx"
    export_onnx(model, path)
    prob = onnx_proba(path, x_te)
    pred = (keras_prob >= 0.5).astype(int)
    parity = {"label_match": float(np.mean((prob >= 0.5).astype(int) == pred)),
              "max_prob_diff": float(np.abs(prob - keras_prob).max())}
    result = {"best": f"MobileNetV2 (alpha {ALPHA}, frozen) + augmentation",
              "test_rows": len(y_te), **scores(y_te, pred), "onnx": parity}
    print(result, f"size={path.stat().st_size / 1024:.0f} KB")
    save_confusion("pneumonia", y_te, pred, "Pneumonia - MobileNetV2")

    # a few test images for the demo, read back from PNG so the stored probability is exact
    out_dir = SITE_DIR / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for label in (1, 0):
        hits = np.flatnonzero((y_te == label) & (pred == label))[:3]
        for i in hits:
            name = f"xray_{'pneumonia' if label else 'normal'}_{i}.png"
            Image.fromarray(data["test_images"][i]).save(out_dir / name)
            pixels = np.asarray(Image.open(out_dir / name), np.float32)[None, ..., None]
            samples.append({"label": label, "file": name,
                            "prob": float(onnx_proba(path, pixels)[0])})
    update_json(MODELS_DIR / "metrics.json", {"pneumonia": result})
    update_json(MODELS_DIR / "samples.json", {"pneumonia": samples})
    print(json.dumps(samples, indent=1))


if __name__ == "__main__":
    main()
