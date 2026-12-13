from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "report" / "build"))

from evaluate import configure_cjk_font  # noqa: E402,F401
from make_compare import EXPERIMENTS, load_metrics  # noqa: E402
from model import read_meta  # noqa: E402


class ReportInputTests(unittest.TestCase):
    def test_all_experiment_metrics_are_present(self) -> None:
        rows = load_metrics()
        self.assertEqual([row["tag"] for row in rows], ["E1", "E2", "E3"])
        self.assertTrue(all(row["samples"] == 548 for row in rows))

    def test_e3_has_per_sample_predictions(self) -> None:
        path = ROOT / "report" / "metrics" / "e3_finetune" / "predictions_test.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 548)
        self.assertEqual({row["真实类别"] for row in rows}, {
            "daisy", "dandelion", "rose", "sunflower", "tulip",
        })

    def test_model_config_matches_checkpoint_metadata(self) -> None:
        checkpoint = ROOT / "models" / "best_model.pth"
        config_path = ROOT / "models" / "model_config.json"
        if not checkpoint.exists():
            self.skipTest("best_model.pth is an ignored runtime artifact")
        import json

        checkpoint_meta = read_meta(checkpoint)
        config_meta = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(checkpoint_meta, config_meta)

    def test_history_files_are_reproducibility_inputs(self) -> None:
        for _, _, run, _ in [
            ("E1", "", "baseline_cnn_lr1e-3", ""),
            ("E2", "", "resnet18_frozen_lr1e-3", ""),
            ("E3", "", "resnet18_finetune_lr3e-4", ""),
        ]:
            path = ROOT / "runs" / run / "history.csv"
            self.assertTrue(path.exists(), path)


if __name__ == "__main__":
    unittest.main()
