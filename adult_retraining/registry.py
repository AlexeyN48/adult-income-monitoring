"""Version the baseline and the checked PyCaret candidate in MLflow Registry."""
import hashlib
import json
from pathlib import Path

from catboost import CatBoostClassifier
import mlflow
from mlflow.exceptions import MlflowException

from .automl import describe_run, finished_candidate

MODEL_NAME = "adult-income"


def ensure_registered_model(client):
    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(MODEL_NAME)


def find_version(client, role, digest):
    for version in client.search_model_versions(f"name = '{MODEL_NAME}'"):
        if version.tags.get("role") == role and version.tags.get("sha256") == digest:
            return version
    return None


def set_stage(client, version, stage):
    if version.current_stage == "None":
        return client.transition_model_version_stage(
            name=MODEL_NAME, version=version.version, stage=stage, archive_existing_versions=True,
        )
    return version


def register_baseline(cfg, client):
    model_path = Path(cfg["paths"]["model"])
    report = json.loads((Path(cfg["paths"]["reports"]) / "model_a.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if report["model_sha256"] != digest:
        raise ValueError("CatBoost A checksum does not match its training report.")
    version = find_version(client, "A", digest)
    if version is None:
        experiment = mlflow.set_experiment("adult-income-baseline")
        model = CatBoostClassifier()
        model.load_model(str(model_path))
        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name="baseline-A") as run:
            mlflow.log_metric("validation_f1_gt50k", report["validation_f1"])
            mlflow.catboost.log_model(model, "model", pip_requirements=["catboost==1.2.10", "pandas==2.1.4"])
        version = client.create_model_version(
            MODEL_NAME, run.info.artifact_uri + "/model",
            run_id=run.info.run_id, tags={"role": "A", "sha256": digest},
        )
    return set_stage(client, version, "Production")


def register_candidate(cfg, client, digest):
    run = finished_candidate(client, digest)
    if run is None:
        raise ValueError("No completed PyCaret run was found for this batch.")
    result = describe_run(run)
    if not all(0 <= result[key] <= 1 for key in ("cv_f1_gt50k", "holdout_f1_gt50k")):
        raise ValueError("Candidate F1 failed validation.")
    ensure_registered_model(client)
    baseline = register_baseline(cfg, client)
    version = find_version(client, "B", digest)
    if version is None:
        version = client.create_model_version(
            MODEL_NAME, run.info.artifact_uri + "/model", run_id=run.info.run_id,
            tags={"role": "B", "sha256": digest, "selection_metric": "f1_gt50k"},
        )
    candidate = set_stage(client, version, "Staging")
    return {
        **result,
        "model_name": MODEL_NAME,
        "model_version": candidate.version,
        "stage": candidate.current_stage,
        "baseline_version": baseline.version,
        "baseline_stage": baseline.current_stage,
    }
