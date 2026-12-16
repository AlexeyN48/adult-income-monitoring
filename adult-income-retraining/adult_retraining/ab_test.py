"""Replay the held-out Adult batch through Flask and evaluate the logged A/B test."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
import yaml

from .baseline import FEATURES
from .data import POSITIVE_LABEL

BOOTSTRAP_ROUNDS = 20_000
BOOTSTRAP_SEED = 42
STAGES = {"A": "Production", "B": "Staging"}


def load_holdout(processed_dir):
    directory = processed_dir / "batches"
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    split = manifest["splits"]["ab_test"]
    artifact = split["files"]["age_shift"]
    if manifest["age_delta"] != 5 or artifact["file"] != "ab_test_age_shift.csv":
        raise ValueError("Expected the held-out A/B split with age +5 years.")
    source = directory / artifact["file"]
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != artifact["sha256"]:
        raise ValueError("A/B batch checksum mismatch.")
    holdout = pd.read_csv(BytesIO(raw), keep_default_na=False).set_index("row_id", verify_integrity=True)
    if len(holdout) != split["rows"] or set(holdout.income) != {"<=50K", POSITIVE_LABEL}:
        raise ValueError("Invalid A/B batch size or labels.")
    retraining = pd.read_csv(
        directory / manifest["splits"]["retraining"]["files"]["age_shift"]["file"],
        usecols=["row_id"],
    )
    if set(holdout.index).intersection(retraining.row_id):
        raise ValueError("A/B rows overlap with the retraining batch.")
    return holdout, source, artifact["sha256"]


def call(router, path, method="GET", body=None):
    raw = json.dumps(body).encode() if body is not None else None
    request = Request(router + path, method=method, data=raw, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=130) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"{path} returned HTTP {exc.code}: {exc.read(500).decode(errors='replace')}") from exc


def replay(router, holdout, experiment_id):
    original_share = call(router, "/traffic")["a_percent"]
    responses = {}
    try:
        if call(router, "/traffic", "PUT", {"a_percent": 50}) != {"a_percent": 50, "b_percent": 50}:
            raise RuntimeError("The router did not apply the 50/50 split.")
        for position, (row_id, features) in enumerate(holdout[FEATURES].to_dict("index").items(), 1):
            response = call(router, "/predict", "POST", {
                "user_id": row_id, "features": features, "experiment_id": experiment_id,
            })
            if response["user_id"] != row_id or response["experiment_id"] != experiment_id:
                raise RuntimeError(f"Router response does not match request for {row_id}.")
            responses[response["request_id"]] = (response, features)
            if position % 500 == 0 or position == len(holdout):
                print(f"Scored {position}/{len(holdout)} held-out rows", flush=True)
    finally:
        if call(router, "/traffic")["a_percent"] == 50 and original_share != 50:
            call(router, "/traffic", "PUT", {"a_percent": original_share})
    return responses


def checked_predictions(db_path, experiment_id, holdout, responses):
    uri = db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        predicted = pd.read_sql_query(
            "SELECT * FROM predictions WHERE experiment_id = ?", db, params=[experiment_id]
        )
    if (
        len(predicted) != len(holdout)
        or not predicted.user_id.is_unique
        or set(predicted.user_id) != set(holdout.index)
        or set(predicted.request_id) != set(responses)
        or not predicted.http_status.eq(200).all()
        or not predicted.a_percent.eq(50).all()
        or set(predicted.arm) != set(STAGES)
    ):
        raise RuntimeError("Prediction log does not match the complete 50/50 replay.")
    for row in predicted.itertuples(index=False):
        response, features = responses[row.request_id]
        if (
            json.loads(row.features_json) != features
            or not all(
                getattr(row, key) == response[key] for key in
                ("arm", "stage", "model_name", "model_version", "prediction", "probability_gt50k")
            )
            or row.stage != STAGES[row.arm]
            or row.arm != ("A" if row.bucket < 5000 else "B")
        ):
            raise RuntimeError(f"Prediction log row differs from response or routing: {row.request_id}")
    return predicted.join(holdout[["income"]], on="user_id", validate="one_to_one")


def positive_f1(counts):
    _, fp, fn, tp = np.moveaxis(np.asarray(counts), -1, 0)
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0)


def arm_metrics(rows):
    if rows[["model_name", "model_version", "stage"]].drop_duplicates().shape[0] != 1:
        raise RuntimeError("A model version changed during the experiment.")
    y_true = rows.income.eq(POSITIVE_LABEL)
    y_pred = rows.prediction.eq(POSITIVE_LABEL)
    if y_true.nunique() != 2:
        raise RuntimeError("Both label classes must occur in each arm.")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[False, True]).ravel().tolist()
    return {
        "name": rows.model_name.iat[0],
        "version": rows.model_version.iat[0],
        "stage": rows.stage.iat[0],
        "rows": len(rows),
        "true_positives_total": tp + fn,
        "accuracy": (tp + tn) / len(rows),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "f1": float(positive_f1([tn, fp, fn, tp])),
        "roc_auc": float(roc_auc_score(y_true, rows.probability_gt50k)),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def bootstrap_difference(arms):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    scores = {}
    for arm, metrics in arms.items():
        counts = np.array([metrics["confusion"][key] for key in ("tn", "fp", "fn", "tp")])
        samples = rng.multinomial(metrics["rows"], counts / metrics["rows"], size=BOOTSTRAP_ROUNDS)
        scores[arm] = positive_f1(samples)
    return np.quantile(scores["B"] - scores["A"], [0.025, 0.975]).tolist()


def render_report(result):
    def number(x, signed=False):
        return format(x, "+.4f" if signed else ".4f").replace(".", ",")

    completed = datetime.fromisoformat(result["finished_at_utc"]).astimezone(ZoneInfo("Asia/Tashkent"))
    row_count = f"{result['rows']:,}".replace(",", " ")
    rounds = f"{result['bootstrap_rounds']:,}".replace(",", " ")
    lines = [
        "# A/B-тест Adult Income при сдвиге возраста на +5 лет", "",
        f"Прогон `{result['experiment_id']}` завершён {completed:%d.%m.%Y в %H:%M} по Ташкенту.",
        f"Через Flask прошли все {row_count} записей отложенной выборки со сдвигом +5 лет.",
        "`row_id` использовался как `user_id`. В роутер передавались 13 признаков. "
        "Реальную метку дохода присоединили после получения прогноза.",
        "Доля трафика была настроена на 50/50. Фактическое число записей в каждой группе зависит от хеша идентификатора.", "",
        "| Группа | MLflow | Строк | Меток >50K | F1 >50K | Accuracy | Precision | Recall | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, m in result["arms"].items():
        lines.append(
            f"| {arm} | v{m['version']}, {m['stage']} | {m['rows']} | {m['true_positives_total']} | "
            f"{number(m['f1'])} | {number(m['accuracy'])} | {number(m['precision'])} | "
            f"{number(m['recall'])} | {number(m['roc_auc'])} |"
        )
    lines += ["", "| Группа | TN | FP | FN | TP |", "|---|---:|---:|---:|---:|"]
    for arm, m in result["arms"].items():
        matrix = m["confusion"]
        lines.append(f"| {arm} | {matrix['tn']} | {matrix['fp']} | {matrix['fn']} | {matrix['tp']} |")
    lower, upper = result["ci95"]
    decision = "рекомендовать перевод B в Production" if result["promote_b"] else "оставить A в Production"
    if result["promote_b"]:
        interpretation = "Весь интервал лежит выше нуля. Критерий перевода B выполнен."
    elif upper < 0:
        interpretation = "Весь интервал лежит ниже нуля. F1 кандидата B ниже F1 модели A на этой выборке."
    else:
        interpretation = "Интервал включает ноль. Прогона недостаточно, чтобы подтвердить преимущество B по F1."
    lines += [
        "", "## Решение по Production", "",
        f"`F1(B) − F1(A)` = **{number(result['f1_difference'], signed=True)}**. "
        f"95% доверительный интервал **от {number(lower, signed=True)} до {number(upper, signed=True)}**.", "",
        f"**Решение — {decision}.** Критерий перевода B — нижняя граница интервала строго выше нуля.",
        interpretation, "",
        f"Интервал рассчитан процентильным бутстрэпом по {rounds} повторных выборок "
        f"(seed {result['bootstrap_seed']}), независимо внутри A и B с сохранением числа записей каждой группы.",
        "Полученная оценка относится к учебному прогону на Adult со сдвигом возраста.", "",
        f"Данные `{result['source']}`. SHA-256 `{result['source_sha256']}`.",
        f"Журнал `{result['log']}`, таблица `predictions`, фильтр `experiment_id={result['experiment_id']}`.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router", default="http://router:8000")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    holdout, source, sha = load_holdout(Path(cfg["paths"]["processed_data"]))
    report_root = Path(cfg["paths"]["reports"]) / "ab"
    db_path = report_root / "router.sqlite3"
    experiment_id = f"stage6-age-shift-{uuid4().hex[:12]}"
    print(f"Experiment: {experiment_id}", flush=True)
    responses = replay(args.router.rstrip("/"), holdout, experiment_id)
    rows = checked_predictions(db_path, experiment_id, holdout, responses)
    arms = {arm: arm_metrics(rows[rows.arm.eq(arm)]) for arm in STAGES}
    if (arms["A"]["name"], arms["A"]["version"]) == (arms["B"]["name"], arms["B"]["version"]):
        raise RuntimeError("The A/B arms received the same model version.")
    ci95 = bootstrap_difference(arms)
    result = {
        "experiment_id": experiment_id,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "rows": len(holdout), "arms": arms,
        "f1_difference": arms["B"]["f1"] - arms["A"]["f1"], "ci95": ci95,
        "bootstrap_rounds": BOOTSTRAP_ROUNDS, "bootstrap_seed": BOOTSTRAP_SEED,
        "promote_b": ci95[0] > 0,
        "source": source.as_posix(), "source_sha256": sha, "log": db_path.as_posix(),
    }
    folder = report_root / experiment_id
    folder.mkdir(parents=True)
    (folder / "report.md").write_text(render_report(result), encoding="utf-8")
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {folder / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
