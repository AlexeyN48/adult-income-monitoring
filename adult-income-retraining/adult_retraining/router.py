"""Flask endpoint for the Adult Income A/B experiment."""
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from flask import Flask, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge
import mlflow
import pandas as pd

from .baseline import CATEGORICAL, FEATURES
from .data import POSITIVE_LABEL

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
DB_PATH = Path(os.environ.get("ADULT_ROUTER_DB", "reports/ab/router.sqlite3"))
MODEL_NAME = os.environ.get("ADULT_REGISTRY_MODEL", "adult-income")
STAGES = {"A": "Production", "B": "Staging"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS traffic (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    a_percent INTEGER NOT NULL CHECK (a_percent IN (50, 70))
);
INSERT OR IGNORE INTO traffic (id, a_percent) VALUES (1, 70);
CREATE TABLE IF NOT EXISTS predictions (
    request_id TEXT PRIMARY KEY,
    requested_at_utc TEXT NOT NULL,
    experiment_id TEXT,
    user_id TEXT,
    features_json TEXT,
    bucket INTEGER,
    a_percent INTEGER,
    arm TEXT,
    model_name TEXT,
    stage TEXT,
    model_version TEXT,
    probability_gt50k REAL,
    prediction TEXT,
    http_status INTEGER NOT NULL,
    error TEXT
);
"""


def open_db():
    return sqlite3.connect(DB_PATH, timeout=10)


def initialize():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(open_db()) as db, db:
        db.executescript(SCHEMA)


def traffic_share():
    with closing(open_db()) as db:
        return db.execute("SELECT a_percent FROM traffic WHERE id = 1").fetchone()[0]


def valid_text(value):
    return (
        isinstance(value, str)
        and 0 < len(value) <= 128
        and bool(value.strip())
        and not any("\ud800" <= char <= "\udfff" for char in value)
    )


def validate_features(features):
    if not isinstance(features, dict) or set(features) != set(FEATURES):
        raise ValueError(f"features must contain exactly these fields: {', '.join(FEATURES)}")
    for field in FEATURES:
        value = features[field]
        if field in CATEGORICAL:
            if not valid_text(value):
                raise ValueError(f"{field} must be a nonempty string of at most 128 characters.")
        elif type(value) is not int or not 0 <= value < 2**63:
            raise ValueError(f"{field} must be a nonnegative integer.")


def bucket_for(user_id):
    hashed = hashlib.sha256(user_id.encode("utf-8")).digest()
    return int.from_bytes(hashed[:8], "big") % 10_000


@lru_cache(maxsize=2)
def load_model(version, role):
    uri = f"models:/{MODEL_NAME}/{version}"
    if role == "A":
        return mlflow.catboost.load_model(uri)
    if role == "B":
        return mlflow.sklearn.load_model(uri)
    raise RuntimeError(f"No loader registered for model role {role!r}.")


def store_prediction(row):
    with closing(open_db()) as db, db:
        db.execute(
            """
            INSERT INTO predictions (
                request_id, requested_at_utc, experiment_id, user_id, features_json,
                bucket, a_percent, arm, model_name, stage, model_version,
                probability_gt50k, prediction, http_status, error
            ) VALUES (
                :request_id, :requested_at_utc, :experiment_id, :user_id, :features_json,
                :bucket, :a_percent, :arm, :model_name, :stage, :model_version,
                :probability_gt50k, :prediction, :http_status, :error
            )
            """,
            row,
        )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.route("/traffic", methods=["GET", "PUT"])
def traffic():
    if request.method == "PUT":
        payload = request.get_json(silent=True)
        a_percent = payload.get("a_percent") if isinstance(payload, dict) else None
        if type(a_percent) is not int or a_percent not in (50, 70):
            return {"error": "a_percent must be 70 or 50."}, 400
        with closing(open_db()) as db, db:
            db.execute("UPDATE traffic SET a_percent = ? WHERE id = 1", (a_percent,))
    else:
        a_percent = traffic_share()
    return {"a_percent": a_percent, "b_percent": 100 - a_percent}


@app.post("/predict")
def predict():
    row = dict.fromkeys((
        "experiment_id", "user_id", "features_json", "bucket", "a_percent", "arm",
        "model_name", "stage", "model_version", "probability_gt50k", "prediction", "error",
    ))
    row.update(
        request_id=uuid4().hex,
        requested_at_utc=datetime.now(timezone.utc).isoformat(),
        http_status=400,
    )
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object.")
        user_id = payload.get("user_id")
        if not valid_text(user_id):
            raise ValueError("user_id must be a nonempty string of at most 128 characters.")
        row["user_id"] = user_id
        experiment_id = payload.get("experiment_id", "default")
        if not valid_text(experiment_id):
            raise ValueError("experiment_id must be a nonempty string of at most 128 characters.")
        row["experiment_id"] = experiment_id
        features = payload.get("features")
        validate_features(features)
    except RequestEntityTooLarge:
        row.update(error="The request body exceeds 16 KiB.", http_status=413)
    except ValueError as exc:
        row["error"] = str(exc)
    else:
        bucket = bucket_for(user_id)
        a_percent = traffic_share()
        arm = "A" if bucket < a_percent * 100 else "B"
        stage = STAGES[arm]
        row.update(
            features_json=json.dumps(features, ensure_ascii=False, sort_keys=True),
            bucket=bucket, a_percent=a_percent, arm=arm, model_name=MODEL_NAME, stage=stage,
        )
        try:
            versions = mlflow.MlflowClient().get_latest_versions(MODEL_NAME, stages=[stage])
            if not versions:
                raise LookupError(f"MLflow stage {stage} has no model.")
            version = versions[0]
            row["model_version"] = version.version
            model = load_model(version.version, version.tags.get("role"))
            positive_index = list(model.classes_).index(1)
            probability = float(model.predict_proba(pd.DataFrame([features], columns=FEATURES))[0, positive_index])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Model returned an invalid probability.")
        except Exception:
            app.logger.exception("Prediction failed for request %s", row["request_id"])
            row.update(error="The assigned model is unavailable.", http_status=503)
        else:
            row.update(
                probability_gt50k=probability,
                prediction=POSITIVE_LABEL if probability >= 0.5 else "<=50K",
                http_status=200,
            )
    store_prediction(row)
    keys = (
        "request_id", "user_id", "experiment_id", "arm", "model_name", "stage",
        "model_version", "probability_gt50k", "prediction", "error",
    )
    return jsonify({key: row[key] for key in keys if row[key] is not None}), row["http_status"]


initialize()
