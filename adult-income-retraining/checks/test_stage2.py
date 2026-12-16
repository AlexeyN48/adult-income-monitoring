"""Checks for leakage, repeatability and the paired age-shift variants."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from adult_retraining.batches import prepare_batches


class StageTwoTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name)
        self.cfg = {
            "paths": {"processed_data": str(self.folder)},
            "project": {"random_seed": 42},
            "batches": {"retraining_fraction": 0.6},
            "scenario": {"age_delta": 5},
        }
        self.current = pd.DataFrame({
            "row_id": [f"adult.test:{i}" for i in range(20)],
            "age": list(range(20, 40)),
            "income": ["<=50K"] * 15 + [">50K"] * 5,
        })

    def write_current(self, frame):
        csv = self.folder / "current.csv"
        frame.to_csv(csv, index=False)
        checksum = hashlib.sha256(csv.read_bytes()).hexdigest()
        manifest = self.folder / "data_manifest.json"
        manifest.write_text(json.dumps({"checksums": {csv.name: checksum}}), encoding="utf-8")

    def test_splits_cover_source_and_shift_only_age(self):
        self.write_current(self.current)
        info = prepare_batches(self.cfg)
        folder = self.folder / "batches"
        original = self.current.set_index("row_id")
        member_ids = {}
        for name, sizes in {"retraining": (9, 3), "ab_test": (6, 2)}.items():
            split = info["splits"][name]
            self.assertEqual(split["class_counts"], dict(zip(("<=50K", ">50K"), sizes)))
            files = split["files"]
            base_file = folder / files["baseline"]["file"]
            base = pd.read_csv(base_file).set_index("row_id")
            shifted = pd.read_csv(folder / files["age_shift"]["file"]).set_index("row_id")
            pd.testing.assert_frame_equal(base, original.loc[base.index])
            pd.testing.assert_frame_equal(shifted, base.assign(age=base.age + 5))
            for artifact in files.values():
                actual = hashlib.sha256((folder / artifact["file"]).read_bytes()).hexdigest()
                self.assertEqual(actual, artifact["sha256"])
            member_ids[name] = set(base.index)
        self.assertFalse(member_ids["retraining"] & member_ids["ab_test"])
        self.assertEqual(member_ids["retraining"] | member_ids["ab_test"], set(original.index))

    def test_membership_is_independent_of_source_row_order(self):
        self.write_current(self.current)
        first = prepare_batches(self.cfg)
        self.write_current(self.current.sample(frac=1, random_state=8))
        self.assertEqual(first, prepare_batches(self.cfg))

    def test_duplicate_row_id_is_rejected(self):
        self.current.loc[19, "row_id"] = self.current.loc[0, "row_id"]
        self.write_current(self.current)
        with self.assertRaisesRegex(ValueError, "distinct, nonempty row_id"):
            prepare_batches(self.cfg)
