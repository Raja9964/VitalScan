"""Train and compare the tabular models, export the best one per disease to ONNX.

Run: python -m vitalscan.train
"""
import json

import matplotlib
import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import DOCS_DIR, MODELS_DIR, SEED, TABULAR, TEST_SIZE
from .data import load_tabular
from .schema import TABULAR_SCHEMAS, columns_by_kind

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {"logreg": "Logistic Regression", "knn": "KNN", "tree": "Decision Tree",
         "forest": "Random Forest", "gboost": "Gradient Boosting"}

FOREST_SPACE = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [None, 4, 6, 8, 12],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.5],
}


def make_pipeline(disease, model):
    kinds = columns_by_kind(disease)
    parts = [
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), kinds["num"]),
        ("bin", SimpleImputer(strategy="most_frequent"), kinds["bin"]),
    ]
    if kinds["cat"]:
        parts.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), kinds["cat"]))
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", model)])


def candidates():
    return {
        "logreg": LogisticRegression(max_iter=2000),
        "knn": KNeighborsClassifier(n_neighbors=7),
        "tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "forest": RandomForestClassifier(random_state=SEED),
        "gboost": GradientBoostingClassifier(random_state=SEED),
    }


def scores(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
    }


def save_confusion(disease, y_true, y_pred, title):
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=120)
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["negative", "positive"], cmap="Blues", colorbar=False,
        ax=ax)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(DOCS_DIR / f"cm_{disease}.png")
    plt.close(fig)


def export_onnx(pipe, n_features, path):
    onx = to_onnx(pipe, initial_types=[("features", FloatTensorType([None, n_features]))],
                  options={id(pipe.named_steps["model"]): {"zipmap": False}},
                  target_opset={"": 17, "ai.onnx.ml": 3})
    path.write_bytes(onx.SerializeToString())


def onnx_proba(path, X):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {"features": X.astype(np.float32)})[1][:, 1]


def pick_samples(X_test, y_test, pred, proba):
    # one complete, correctly classified row per class for the demo buttons
    out = []
    for label in (1, 0):
        ok = (y_test == label) & (pred == label) & ~np.isnan(X_test).any(axis=1)
        i = int(np.flatnonzero(ok)[0])
        # str() of a float32 is its shortest exact form, so the browser rebuilds the same input
        features = [float(str(v)) for v in X_test[i]]
        out.append({"label": label, "features": features, "prob": float(proba[i])})
    return out


def train_one(disease):
    X, y = load_tabular(disease)
    X, y = X.to_numpy(np.float32), y.to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                              random_state=SEED)
    results, fitted = {}, {}
    for key, model in candidates().items():
        pipe = make_pipeline(disease, model)
        if key == "forest":
            search = RandomizedSearchCV(pipe, FOREST_SPACE, n_iter=10, cv=5, random_state=SEED,
                                        n_jobs=2)
            search.fit(X_tr, y_tr)
            pipe, cv = search.best_estimator_, search.best_score_
        else:
            cv = cross_val_score(pipe, X_tr, y_tr, cv=5).mean()
            pipe.fit(X_tr, y_tr)
        results[key] = {"cv_accuracy": round(float(cv), 4), **scores(y_te, pipe.predict(X_te))}
        fitted[key] = pipe
        print(f"  {NAMES[key]:20s} cv={cv:.4f} test={results[key]['accuracy']:.4f}")

    # chosen on cross-validation, so the test set stays untouched
    best = max(results, key=lambda k: results[k]["cv_accuracy"])
    pipe = fitted[best]
    path = MODELS_DIR / f"{disease}.onnx"
    export_onnx(pipe, X.shape[1], path)

    proba = onnx_proba(path, X_te)
    pred = pipe.predict(X_te)
    parity = {
        "label_match": float(np.mean((proba >= 0.5).astype(int) == pred)),
        "max_prob_diff": float(np.abs(proba - pipe.predict_proba(X_te)[:, 1]).max()),
    }
    print(f"  best={NAMES[best]}  onnx parity={parity}  size={path.stat().st_size / 1024:.0f} KB")
    save_confusion(disease, y_te, pred, f"{TABULAR_SCHEMAS[disease]['title']} - {NAMES[best]}")
    summary = {"best": NAMES[best], "test_rows": len(y_te), **results[best], "onnx": parity,
               "models": {NAMES[k]: v for k, v in results.items()}}
    return summary, pick_samples(X_te, y_te, pred, proba)


def update_json(path, entries):
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(entries)
    path.write_text(json.dumps(data, indent=2))


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)
    metrics, samples = {}, {}
    for disease in TABULAR:
        print(disease)
        metrics[disease], samples[disease] = train_one(disease)
    update_json(MODELS_DIR / "metrics.json", metrics)
    update_json(MODELS_DIR / "samples.json", samples)
    schema = {d: TABULAR_SCHEMAS[d] for d in TABULAR}
    (MODELS_DIR / "schema.json").write_text(json.dumps(schema, indent=1))


if __name__ == "__main__":
    main()
