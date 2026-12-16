"""Stage 1: baseline classifier and an independent age-shift batch."""
import hashlib
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score

from .data import CAT_COLUMNS, POSITIVE_LABEL, RAW_COLUMNS

FEATURES = [name for name in RAW_COLUMNS if name not in ("sex", "income")]
CATEGORICAL = [name for name in CAT_COLUMNS if name in FEATURES]


def load_split(cfg, name):
    folder = Path(cfg["paths"]["processed_data"])
    path = folder / f"{name}.csv"
    manifest = json.loads((folder / "data_manifest.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["checksums"][path.name]:
        raise ValueError(f"Checksum mismatch: {path}")
    return pd.read_csv(path, keep_default_na=False)


def train(cfg):
    train_data = load_split(cfg, "train")
    validation = load_split(cfg, "validation")
    options = dict(cfg["model"])
    patience = options.pop("early_stopping_rounds")
    model = CatBoostClassifier(
        **options, loss_function="Logloss", eval_metric="F1",
        random_seed=cfg["project"]["random_seed"], task_type="CPU",
        allow_writing_files=False, verbose=False,
    )
    model.fit(
        train_data[FEATURES], train_data.income.eq(POSITIVE_LABEL).astype(int),
        cat_features=CATEGORICAL,
        eval_set=(validation[FEATURES], validation.income.eq(POSITIVE_LABEL).astype(int)),
        early_stopping_rounds=patience,
    )
    path = Path(cfg["paths"]["model"])
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))
    probabilities = model.predict_proba(validation[FEATURES])[:, 1]
    result = {
        "model": "A", "positive_label": POSITIVE_LABEL, "features": FEATURES,
        "train_rows": len(train_data), "validation_rows": len(validation),
        "validation_f1": float(f1_score(validation.income.eq(POSITIVE_LABEL), probabilities >= 0.5)),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    folder = Path(cfg["paths"]["reports"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model_a.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def predict(cfg, record):
    if not isinstance(record, dict) or set(record) != set(FEATURES):
        raise ValueError(f"Expected these {len(FEATURES)} features: {FEATURES}")
    model = CatBoostClassifier()
    model.load_model(str(cfg["paths"]["model"]))
    frame = pd.DataFrame([record], columns=FEATURES)
    probability = float(model.predict_proba(frame)[0, 1])
    return {"model": "A", "probability_gt50k": probability,
            "prediction": POSITIVE_LABEL if probability >= 0.5 else "<=50K"}


def age_shift(cfg):
    source = load_split(cfg, "current")
    delta = cfg["scenario"]["age_delta"]
    shifted = source.assign(age=source.age + delta)
    folder = Path(cfg["paths"]["processed_data"])
    path = folder / "current_age_shift.csv"
    shifted.to_csv(path, index=False)
    return {"file": str(path), "rows": len(shifted), "age_delta": delta,
            "original_mean_age": float(source.age.mean()), "shifted_mean_age": float(shifted.age.mean())}
