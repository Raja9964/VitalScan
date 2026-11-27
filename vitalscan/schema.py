"""Feature definitions shared by training, the Flask app and the static demo.

kind: "num" -> median impute + scale, "bin" -> 0/1 flag, "cat" -> one-hot.
"""


def num(name, label, unit, lo, hi, step=1, kind="num"):
    return {"name": name, "label": label, "unit": unit, "kind": kind,
            "input": "number", "min": lo, "max": hi, "step": step}


def choice(name, label, options, kind="bin"):
    opts = [{"value": v, "label": t} for v, t in options.items()]
    return {"name": name, "label": label, "unit": "", "kind": kind, "input": "select",
            "options": opts, "min": min(options), "max": max(options)}


YES_NO = {0: "No", 1: "Yes"}

HEART = {
    "title": "Heart disease",
    "organ": "Cardiovascular",
    "positive": "Heart disease likely",
    "negative": "No heart disease detected",
    "features": [
        num("age", "Age", "years", 18, 100),
        choice("sex", "Sex", {0: "Female", 1: "Male"}),
        choice("cp", "Chest pain type", {1: "Typical angina", 2: "Atypical angina",
                                          3: "Non-anginal pain", 4: "Asymptomatic"}, "cat"),
        num("trestbps", "Resting blood pressure", "mm Hg", 80, 220),
        num("chol", "Serum cholesterol", "mg/dl", 100, 600),
        choice("fbs", "Fasting blood sugar > 120 mg/dl", YES_NO),
        choice("restecg", "Resting ECG", {0: "Normal", 1: "ST-T wave abnormality",
                                          2: "Left ventricular hypertrophy"}, "cat"),
        num("thalach", "Max heart rate achieved", "bpm", 60, 220),
        choice("exang", "Exercise-induced angina", YES_NO),
        num("oldpeak", "ST depression after exercise", "mm", 0, 7, 0.1),
        choice("slope", "Slope of peak exercise ST", {1: "Upsloping", 2: "Flat",
                                                      3: "Downsloping"}, "cat"),
        choice("ca", "Major vessels seen on fluoroscopy", {0: "0", 1: "1", 2: "2", 3: "3"}, "num"),
        choice("thal", "Thallium stress test", {3: "Normal", 6: "Fixed defect",
                                                7: "Reversible defect"}, "cat"),
    ],
}

KIDNEY = {
    "title": "Chronic kidney disease",
    "organ": "Renal",
    "positive": "Chronic kidney disease likely",
    "negative": "No chronic kidney disease detected",
    "features": [
        num("age", "Age", "years", 1, 100),
        num("bp", "Blood pressure (diastolic)", "mm Hg", 40, 200),
        choice("sg", "Urine specific gravity", {1.005: "1.005", 1.010: "1.010", 1.015: "1.015",
                                                1.020: "1.020", 1.025: "1.025"}, "num"),
        choice("al", "Albumin (urine dipstick)", {i: str(i) for i in range(6)}, "num"),
        choice("su", "Sugar (urine dipstick)", {i: str(i) for i in range(6)}, "num"),
        choice("rbc", "Red blood cells in urine", {0: "Normal", 1: "Abnormal"}),
        choice("pc", "Pus cells", {0: "Normal", 1: "Abnormal"}),
        choice("pcc", "Pus cell clumps", {0: "Not present", 1: "Present"}),
        choice("ba", "Bacteria", {0: "Not present", 1: "Present"}),
        num("bgr", "Blood glucose (random)", "mg/dl", 20, 500),
        num("bu", "Blood urea", "mg/dl", 1, 400),
        num("sc", "Serum creatinine", "mg/dl", 0.1, 80, 0.1),
        num("sod", "Sodium", "mEq/L", 100, 170),
        num("pot", "Potassium", "mEq/L", 2, 10, 0.1),
        num("hemo", "Haemoglobin", "g/dl", 3, 20, 0.1),
        num("pcv", "Packed cell volume", "%", 5, 60),
        num("wbcc", "White blood cell count", "cells/cumm", 2000, 30000, 100),
        num("rbcc", "Red blood cell count", "millions/cmm", 2, 8, 0.1),
        choice("htn", "Hypertension", YES_NO),
        choice("dm", "Diabetes mellitus", YES_NO),
        choice("cad", "Coronary artery disease", YES_NO),
        choice("appet", "Appetite", {0: "Good", 1: "Poor"}),
        choice("pe", "Pedal oedema", YES_NO),
        choice("ane", "Anaemia", YES_NO),
    ],
}

_ma = [num(f"ma{i + 1}", f"Microaneurysms found (confidence {0.5 + i / 10:.1f})", "count",
           0, 250) for i in range(6)]
_ex = [num(f"ex{i + 1}", f"Exudates found (level {i + 1})", "normalised", 0, 500, 0.000001)
       for i in range(8)]

RETINOPATHY = {
    "title": "Diabetic retinopathy",
    "organ": "Retinal",
    "positive": "Signs of diabetic retinopathy",
    "negative": "No signs of diabetic retinopathy",
    "features": [
        choice("quality", "Image quality", {0: "Bad", 1: "Sufficient"}),
        choice("prescreen", "Pre-screening: severe abnormality", YES_NO),
        *_ma,
        *_ex,
        num("macula_od", "Macula to optic disc distance", "normalised", 0, 1, 0.000001),
        num("od_diameter", "Optic disc diameter", "normalised", 0, 1, 0.000001),
        choice("amfm", "AM/FM classifier result", {0: "Negative", 1: "Positive"}),
    ],
}

PNEUMONIA = {
    "title": "Pneumonia (chest X-ray)",
    "organ": "Pulmonary",
    "positive": "Pneumonia likely",
    "negative": "No pneumonia detected",
}

TABULAR_SCHEMAS = {"heart": HEART, "kidney": KIDNEY, "retinopathy": RETINOPATHY}


def feature_names(disease):
    return [f["name"] for f in TABULAR_SCHEMAS[disease]["features"]]


def columns_by_kind(disease):
    groups = {"num": [], "bin": [], "cat": []}
    for i, f in enumerate(TABULAR_SCHEMAS[disease]["features"]):
        groups[f["kind"]].append(i)
    return groups
