# VitalScan

Four disease screening models (heart, kidney, retina, lungs) trained on public data, exported to ONNX and served by a small Flask app and a static in-browser demo.

[![CI](https://github.com/Raja9964/VitalScan/actions/workflows/ci.yml/badge.svg)](https://github.com/Raja9964/VitalScan/actions/workflows/ci.yml)
**[▶ Live demo](https://raja9964.github.io/VitalScan/)** ·
**[IEEE paper](https://ieeexplore.ieee.org/document/11188016)** · DOI [10.1109/ICISC65841.2025.11188016](https://doi.org/10.1109/ICISC65841.2025.11188016)

> Simplified implementation of the method from our IEEE ICISC 2025 paper,
> *"Multi-Disease Detection Using Hybrid Models and Transfer Learning: Cardiovascular, Pulmonary, Retinal and Renal"*.
> The original project code was not kept, so this is a fresh, smaller rebuild of the same approach.

![VitalScan demo](docs/screenshots/demo.png)

## Results

Test accuracy on a stratified 20% hold-out (PneumoniaMNIST uses its official test split).

| Disease | Paper | This implementation |
|---|---|---|
| Renal (chronic kidney disease) | 98.75% (Random Forest) | **98.75%** (Logistic Regression) |
| Pulmonary (pneumonia, X-ray) | 91.00% (MobileNetV2 + augmentation) | **81.57%** (MobileNetV2 α=0.35, frozen, + augmentation) |
| Cardiovascular (heart disease) | 86.41% (Logistic Regression) | **86.89%** (Logistic Regression) |
| Retinal (diabetic retinopathy) | 85.54% (Random Forest) | **73.59%** (Logistic Regression) |

- For each tabular dataset, Logistic Regression, KNN, Decision Tree, Random Forest (RandomizedSearchCV, 10 draws, 5-fold) and Gradient Boosting are compared. The winner is picked on 5-fold cross-validation accuracy of the training split, never on the test set.
- The X-ray model is MobileNetV2 (α=0.35, ImageNet weights, base frozen) with flip/rotation augmentation, 5 epochs, batch 64; it trains in under 2 minutes on a laptop CPU.
- Precision, recall, F1 and every model's scores are in [`models/metrics.json`](models/metrics.json); confusion matrices are in [`docs/`](docs).
- **The numbers are not directly comparable with the paper.** The datasets, splits and X-ray image size differ: here the X-rays are the 28×28 PneumoniaMNIST images upscaled to 96×96, and retinopathy uses the 19 pre-extracted features of the UCI Debrecen set. Test sets are small (61 heart and 80 kidney rows), so a single row moves accuracy by more than 1%.

ONNX check: the exported models give the same labels as scikit-learn and Keras on every test row (largest probability gap 1.2e-5), and the browser demo matches Python onnxruntime on all sample patients and X-rays.

## Datasets

| Disease | Dataset | Size | License |
|---|---|---|---|
| Cardiovascular | [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), Cleveland processed file | 303 rows | CC BY 4.0 |
| Renal | [UCI Chronic Kidney Disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) | 400 rows | CC BY 4.0 |
| Retinal | [UCI Diabetic Retinopathy Debrecen](https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen) | 1151 rows | CC BY 4.0 |
| Pulmonary | [PneumoniaMNIST](https://medmnist.com/) from MedMNIST v2 (Yang et al., *Scientific Data* 2023), derived from Kermany et al. (2018), 28×28 | 5856 images | CC BY 4.0 |

`python -m vitalscan.data` downloads everything into `data/` (not committed). The kidney ARFF file has stray tabs, doubled commas and `?` markers; the parser cleans them and fails loudly on anything unexpected. The sample X-rays in `site/samples/` come from the PneumoniaMNIST test split.

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m vitalscan.data                          # download and clean the data
python -m vitalscan.train && python -m vitalscan.xray   # train, evaluate, export ONNX (a few minutes on CPU)
python -m vitalscan.app                           # start the web app on port 5000
```

`pytest` runs the tests against the committed ONNX models (no download or training needed). The static demo in `site/` loads the same ONNX files with onnxruntime-web; `scripts/parity.cjs` (Playwright) checks that browser and Python predictions agree.

## Project structure

```
vitalscan/
  data.py       download + cleaning for the four datasets
  schema.py     feature definitions shared by training, Flask and the demo
  train.py      tabular pipelines, model comparison, ONNX export
  xray.py       MobileNetV2 transfer learning on PneumoniaMNIST, ONNX export
  predict.py    onnxruntime inference
  app.py        Flask app (templates/index.html)
models/         ONNX models, metrics.json, samples.json, schema.json
site/           static demo for GitHub Pages
docs/           confusion matrices and screenshot
scripts/        browser parity check
tests/          pytest suite with tiny fixtures
```

## Team

Mohammed Amirul Aman, Puneeth S P, Raghavendragoud J Patil and Raja Mohamad, under the guidance of
Prof. Kavyashree I Pattan, Dayananda Sagar University.

## Disclaimer

Educational project, not medical advice. The models are trained on small public datasets and must not be used to diagnose or treat anyone.

## License

MIT, Copyright (c) 2026 Raja Mohamad. See [LICENSE](LICENSE). The datasets keep their own CC BY 4.0 licenses.
