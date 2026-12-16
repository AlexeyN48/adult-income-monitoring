"""Acceptance checks on real artifacts after prepare, train and age-shift."""
import json
from pathlib import Path
import unittest

from catboost import CatBoostClassifier
import pandas as pd
from sklearn.metrics import f1_score
import yaml

from adult_retraining.baseline import FEATURES, load_split, predict


class StageOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))

    def test_age_shift_preserves_source_rows_and_labels(self):
        current = load_split(self.cfg, "current")
        shifted = pd.read_csv("data/processed/current_age_shift.csv", keep_default_na=False)
        pd.testing.assert_frame_equal(current.drop(columns="age"), shifted.drop(columns="age"))
        self.assertTrue((shifted.age - current.age == 5).all())

    def test_saved_model_and_validation_f1(self):
        report = json.loads(Path("reports/model_a.json").read_text(encoding="utf-8"))
        model = CatBoostClassifier()
        model.load_model(self.cfg["paths"]["model"])
        self.assertEqual(len(model.feature_names_), 13)
        self.assertEqual(model.feature_names_, FEATURES)
        self.assertTrue({"sex", "income", "row_id"}.isdisjoint(FEATURES))
        validation = load_split(self.cfg, "validation")
        predictions = model.predict_proba(validation[FEATURES])[:, 1] >= 0.5
        self.assertAlmostEqual(report["validation_f1"], f1_score(validation.income.eq(">50K"), predictions))

    def test_prediction_from_json(self):
        record = json.loads(Path("configs/example_person.json").read_text(encoding="utf-8"))
        result = predict(self.cfg, record)
        self.assertTrue(0 <= result["probability_gt50k"] <= 1)
        self.assertEqual(result["prediction"], ">50K" if result["probability_gt50k"] >= 0.5 else "<=50K")
