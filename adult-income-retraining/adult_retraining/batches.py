"""Build disjoint retraining and A/B datasets from the same current split."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .baseline import load_split
from .data import POSITIVE_LABEL, stratified_partition


def prepare_batches(cfg):
    source = load_split(cfg, "current")
    ids = source["row_id"]
    if ids.astype(str).str.strip().eq("").any() or not ids.is_unique:
        raise ValueError("current must contain a distinct, nonempty row_id for every record.")
    if set(source["income"]) != {"<=50K", POSITIVE_LABEL}:
        raise ValueError("current must contain both Adult income labels.")

    seed = cfg["project"]["random_seed"]
    retraining_fraction = float(cfg["batches"]["retraining_fraction"])
    delta = cfg["scenario"]["age_delta"]
    if type(delta) is not int or delta <= 0:
        raise ValueError("scenario.age_delta must be a positive integer.")
    fractions = {"retraining": retraining_fraction, "ab_test": 1 - retraining_fraction}
    # Normalize row order so membership depends on row IDs, labels and seed.
    splits = stratified_partition(source.sort_values("row_id"), fractions, seed)
    if any(part["income"].nunique() != 2 for part in splits.values()):
        raise ValueError("Both splits must contain both income classes.")
    retraining_ids = set(splits["retraining"]["row_id"])
    ab_ids = set(splits["ab_test"]["row_id"])
    if retraining_ids & ab_ids or retraining_ids | ab_ids != set(ids):
        raise RuntimeError("The splits must cover current with no overlapping row IDs.")

    folder = Path(cfg["paths"]["processed_data"]) / "batches"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "current.csv",
        "source_rows": len(source),
        "seed": seed,
        "age_delta": delta,
        "retraining_fraction": retraining_fraction,
        "overlapping_row_ids": 0,
        "splits": {},
    }
    # Finish writing all files before publishing them. The manifest is published last.
    with TemporaryDirectory(dir=folder) as temp_dir:
        staging = Path(temp_dir)
        for name, part in splits.items():
            variants = {"baseline": part, "age_shift": part.assign(age=part.age + delta)}
            artifacts = {}
            for variant, data in variants.items():
                filename = f"{name}_{variant}.csv"
                file = staging / filename
                data.to_csv(file, index=False, lineterminator="\n")
                artifacts[variant] = {
                    "file": filename,
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                }
            manifest["splits"][name] = {
                "rows": len(part),
                "class_counts": part["income"].value_counts().to_dict(),
                "files": artifacts,
            }
        manifest_file = staging / "manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for file in sorted(staging.glob("*.csv")):
            file.replace(folder / file.name)
        manifest_file.replace(folder / manifest_file.name)

    return manifest
