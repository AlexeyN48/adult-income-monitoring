"""Train a candidate on a verified batch and publish its MLflow artifacts."""
import hashlib
from io import BytesIO
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from pycaret.classification import ClassificationExperiment
from sklearn.metrics import f1_score

from .baseline import CATEGORICAL, FEATURES
from .data import POSITIVE_LABEL

EXPERIMENT = "adult-income-automl"
F1_NAME = "F1 >50K"


def load_training_batch(cfg, digest):
    reports = Path(cfg["paths"]["reports"])
    request_path = reports / "airflow" / "requests" / f"{digest}.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    variant = request["scenario"]
    if variant not in ("baseline", "age_shift"):
        raise ValueError(f"Unknown scenario: {variant}")
    filename = f"retraining_{variant}.csv"
    folder = Path(cfg["paths"]["processed_data"]) / "batches"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["splits"]["retraining"]["files"][variant]
    if (
        request["drift_detected"] is not True
        or request["training_batch"] != f"batches/{filename}"
        or request["training_batch_sha256"] != digest
        or entry != {"file": filename, "sha256": digest}
    ):
        raise ValueError("The request does not match the confirmed retraining batch.")
    raw = (folder / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Retraining batch checksum mismatch.")
    batch = pd.read_csv(BytesIO(raw), keep_default_na=False)
    if set(batch.income) != {"<=50K", POSITIVE_LABEL}:
        raise ValueError("The batch must contain both Adult income labels.")
    frame = batch[FEATURES].copy()
    frame["income"] = batch.income.eq(POSITIVE_LABEL).astype(int)
    return frame


def finished_candidate(client, digest):
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return None
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' AND tags.kind = 'candidate'"
            f" AND tags.batch_sha256 = '{digest}'"
        ),
        max_results=1,
    )
    return next(iter(runs), None)


def describe_run(run):
    params, metrics = run.data.params, run.data.metrics
    return {
        "run_id": run.info.run_id,
        "algorithm": params["algorithm"],
        "train_rows": int(params["train_rows"]),
        "holdout_rows": int(params["holdout_rows"]),
        "cv_f1_gt50k": metrics["cv_f1_gt50k"],
        "holdout_f1_gt50k": metrics["holdout_f1_gt50k"],
    }


def log_comparison_metrics(client, comparison, setup_run, digest):
    """Attach the cross-validation scores to this PyCaret session's child runs."""
    runs = client.search_runs(
        [setup_run.info.experiment_id],
        filter_string=f"attributes.start_time >= {setup_run.info.start_time}",
    )
    root_id = setup_run.info.run_id
    parents = {run.info.run_id: run.data.tags.get("mlflow.parentRunId") for run in runs}
    comparison_runs = []
    for run in runs:
        parent = parents[run.info.run_id]
        while parent and parent != root_id:
            parent = parents.get(parent)
        if parent == root_id:
            comparison_runs.append(run)
    by_name = {run.info.run_name: run.info.run_id for run in comparison_runs}
    if set(by_name) != set(comparison["Model"]) or len(by_name) != len(comparison_runs):
        raise RuntimeError("Could not match the PyCaret comparison results to its MLflow runs.")
    columns = {
        "Accuracy": "cv_accuracy",
        "AUC": "cv_roc_auc",
        "Recall": "cv_recall",
        "Prec.": "cv_precision",
        "F1": "cv_f1_default",
        F1_NAME: "cv_f1_gt50k",
        "Kappa": "cv_kappa",
        "MCC": "cv_mcc",
    }
    for _, row in comparison.iterrows():
        run_id = by_name[row["Model"]]
        client.set_tag(run_id, "comparison_id", root_id)
        client.set_tag(run_id, "batch_sha256", digest)
        for column, metric in columns.items():
            value = float(row[column])
            if math.isfinite(value):
                client.log_metric(run_id, metric, value)


def train_candidate(cfg, client, digest):
    frame = load_training_batch(cfg, digest)
    previous = finished_candidate(client, digest)
    if previous:
        return describe_run(previous)

    settings = cfg["automl"]
    tags = {"batch_sha256": digest, "positive_label": POSITIVE_LABEL}
    experiment = ClassificationExperiment()
    try:
        experiment.setup(
            data=frame,
            target="income",
            categorical_features=CATEGORICAL,
            session_id=cfg["project"]["random_seed"],
            train_size=settings["train_fraction"],
            fold=settings["folds"],
            fold_strategy="stratifiedkfold",
            data_split_stratify=True,
            normalize=True,
            n_jobs=1,
            html=False,
            system_log=False,
            verbose=False,
            log_experiment=True,
            experiment_name=EXPERIMENT,
            experiment_custom_tags={**tags, "kind": "comparison"},
        )
        setup_run = mlflow.active_run()
        experiment.add_metric(
            id="f1_gt50k", name=F1_NAME, score_func=f1_score,
            pos_label=1, average="binary", zero_division=0, multiclass=False,
        )
        best = experiment.compare_models(
            include=settings["algorithms"], sort=F1_NAME, round=8, errors="raise", verbose=False,
        )
        comparison = experiment.pull().copy()
        if len(comparison) != len(settings["algorithms"]):
            raise RuntimeError("The comparison must contain all configured algorithms.")
        cv_f1 = float(comparison.iloc[0][F1_NAME])
        log_comparison_metrics(client, comparison, setup_run, digest)
        holdout = experiment.predict_model(best, encoded_labels=True, verbose=False)
        holdout_f1 = f1_score(
            experiment.get_config("y_test"), holdout["prediction_label"],
            pos_label=1, average="binary", zero_division=0,
        )
        if not (0 <= cv_f1 <= 1 and 0 <= holdout_f1 <= 1):
            raise RuntimeError("Candidate F1 must be finite and between 0 and 1.")
        final = experiment.finalize_model(best)
    finally:
        status = "FAILED" if sys.exc_info()[0] else "FINISHED"
        while mlflow.active_run() is not None:
            mlflow.end_run(status=status)

    tracking = mlflow.set_experiment(EXPERIMENT)
    example = frame[FEATURES].iloc[:5]
    with mlflow.start_run(experiment_id=tracking.experiment_id, run_name="staging-candidate", tags={**tags, "kind": "candidate"}) as run:
        mlflow.log_params({
            "algorithm": type(best).__name__,
            "train_rows": len(frame),
            "holdout_rows": len(holdout),
            "folds": settings["folds"],
            "selection_metric": "f1_gt50k",
        })
        mlflow.log_metrics({"cv_f1_gt50k": cv_f1, "holdout_f1_gt50k": float(holdout_f1)})
        with TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            comparison.to_csv(folder / "comparison.csv", index=False)
            experiment.save_model(final, str(folder / "best_model"), verbose=False)
            mlflow.log_artifact(str(folder / "comparison.csv"))
            mlflow.log_artifact(str(folder / "best_model.pkl"))
        mlflow.sklearn.log_model(
            final,
            artifact_path="model",
            signature=mlflow.models.infer_signature(example, final.predict(example)),
            input_example=example,
            pip_requirements=[f"{name}=={version(name)}" for name in ("mlflow", "pycaret", "scikit-learn", "pandas", "numpy", "lightgbm", "category-encoders")],
        )
    return describe_run(client.get_run(run.info.run_id))
