"""Detect age drift before handing a verified training batch to retraining."""
import csv
from fractions import Fraction
import hashlib
from io import StringIO
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
import pendulum


LOGGER = logging.getLogger(__name__)
THRESHOLD_YEARS = 3
DATA_DIR = Path(os.environ.get("ADULT_PROCESSED_DIR", "/opt/airflow/data/processed"))
REQUESTS_DIR = Path(os.environ.get("ADULT_REQUESTS_DIR", "/opt/airflow/reports/airflow/requests"))


def checked_mean_age(path: Path, expected_digest: str) -> Fraction:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError(f"Checksum mismatch: {path}")
    rows = csv.DictReader(StringIO(raw.decode("utf-8-sig")))
    if "age" not in (rows.fieldnames or ()):
        raise ValueError(f"Missing age column: {path}")
    ages = [int(row["age"]) for row in rows]
    if not ages:
        raise ValueError(f"No records to check: {path}")
    return Fraction(sum(ages), len(ages))


def detect_age_drift(params, ti):
    scenario = params["scenario"]
    train_manifest = json.loads((DATA_DIR / "data_manifest.json").read_text(encoding="utf-8"))
    batches_dir = DATA_DIR / "batches"
    batch_manifest = json.loads((batches_dir / "manifest.json").read_text(encoding="utf-8"))
    artifact = batch_manifest["splits"]["retraining"]["files"][scenario]
    training_file = f"retraining_{scenario}.csv"
    if artifact["file"] != training_file:
        raise ValueError(f"Expected the retraining partition {training_file}.")

    train_mean = checked_mean_age(DATA_DIR / "train.csv", train_manifest["checksums"]["train.csv"])
    current_mean = checked_mean_age(batches_dir / training_file, artifact["sha256"])
    difference = abs(current_mean - train_mean)
    detected = difference > THRESHOLD_YEARS
    result = {
        "scenario": scenario,
        "train_mean_age": float(train_mean),
        "current_mean_age": float(current_mean),
        "difference_years": float(difference),
        "threshold_years": THRESHOLD_YEARS,
        "drift_detected": detected,
        "training_batch": f"batches/{training_file}",
        "training_batch_sha256": artifact["sha256"],
    }
    LOGGER.info("Age drift result: %s", json.dumps(result))
    ti.xcom_push(key="drift_result", value=result)
    return "queue_retraining" if detected else "skip_retraining"


def queue_retraining(ti):
    result = ti.xcom_pull(task_ids="detect_age_drift", key="drift_result")
    if not result or not result["drift_detected"]:
        raise RuntimeError("A confirmed drift result is required to queue retraining.")
    REQUESTS_DIR.mkdir(parents=True, exist_ok=True)
    request = REQUESTS_DIR / f"{result['training_batch_sha256']}.json"
    if request.exists():
        LOGGER.info("Retraining request already exists for this batch: %s", request)
        return str(request)
    with TemporaryDirectory(dir=REQUESTS_DIR) as temporary_dir:
        draft = Path(temporary_dir) / request.name
        draft.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        draft.replace(request)
    LOGGER.info("Saved retraining request: %s", request)
    return str(request)


def run_automl(endpoint, ti):
    result = ti.xcom_pull(task_ids="detect_age_drift", key="drift_result")
    url = os.environ.get("ADULT_AUTOML_URL", "http://automl:8000")
    payload = json.dumps({"sha256": result["training_batch_sha256"]}).encode("utf-8")
    request = Request(f"{url}/{endpoint}", data=payload, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=1000) as response:
            outcome = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"AutoML {endpoint} failed ({exc.code}): {exc.read(500).decode(errors='replace')}") from exc
    LOGGER.info("AutoML %s result: %s", endpoint, json.dumps(outcome))
    return outcome


with DAG(
    dag_id="adult_age_drift",
    description="Retrain a candidate when mean age differs by more than 3 years.",
    schedule="0 0 * * *",
    start_date=pendulum.datetime(2025, 1, 1, tz="Asia/Tashkent"),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,
    params={
        "scenario": Param(
            "baseline",
            type="string",
            enum=["baseline", "age_shift"],
            description="Choose baseline or add five years to age.",
        ),
    },
    tags=["adult-income", "drift"],
) as dag:
    check = BranchPythonOperator(task_id="detect_age_drift", python_callable=detect_age_drift)
    retrain = PythonOperator(task_id="queue_retraining", python_callable=queue_retraining)
    no_drift = EmptyOperator(task_id="skip_retraining")
    train_b = PythonOperator(
        task_id="train_candidate", python_callable=run_automl, op_kwargs={"endpoint": "train"},
    )
    register_b = PythonOperator(
        task_id="register_candidate", python_callable=run_automl, op_kwargs={"endpoint": "register"},
    )
    check >> [retrain, no_drift]
    retrain >> train_b >> register_b
