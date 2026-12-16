"""Internal HTTP entry points for the Airflow retraining tasks."""
import os
from pathlib import Path
import re

from flask import Flask, jsonify, request
import mlflow
import yaml

from .automl import train_candidate
from .registry import register_candidate

app = Flask(__name__)


@app.get("/health")
def health():
    return {"status": "ok"}


def handle(operation):
    payload = request.get_json()
    digest = payload.get("sha256") if isinstance(payload, dict) else None
    if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        return jsonify(error="Expected a lowercase SHA-256 batch digest."), 400
    config_path = Path(os.environ.get("ADULT_CONFIG", "configs/base.yaml"))
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    try:
        return jsonify(operation(cfg, mlflow.MlflowClient(), digest))
    except (ValueError, FileNotFoundError) as exc:
        return jsonify(error=str(exc)), 422


@app.post("/train")
def train():
    return handle(train_candidate)


@app.post("/register")
def register():
    return handle(register_candidate)
