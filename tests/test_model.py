from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import (  # noqa: E402
    BaselineCNN,
    default_meta,
    load_model,
    save_checkpoint,
    validate_meta_compatibility,
)


class ModelContractTests(unittest.TestCase):
    def test_safe_checkpoint_round_trip(self) -> None:
        model = BaselineCNN()
        meta = default_meta("custom_cnn", image_size=128)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pth"
            save_checkpoint(path, model, meta)
            loaded, loaded_meta = load_model(path)
        self.assertEqual(loaded_meta["classes"], meta["classes"])
        self.assertEqual(sum(parameter.numel() for parameter in loaded.parameters()), 1_174_501)

    def test_checkpoint_rejects_non_tensor_state(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pth"
            torch.save({"state_dict": {"bad": "not a tensor"}, "meta": default_meta("custom_cnn")}, path)
            with self.assertRaises(ValueError):
                load_model(path)

    def test_config_cannot_reorder_classes(self) -> None:
        checkpoint = default_meta("resnet18")
        config = dict(checkpoint)
        config["classes"] = list(reversed(config["classes"]))
        with self.assertRaises(ValueError):
            validate_meta_compatibility(checkpoint, config)

    def test_frozen_metadata_describes_training_strategy(self) -> None:
        meta = default_meta("resnet18", extra={"freeze_backbone": True})
        self.assertIn("冻结主干", meta["model_name"])
        self.assertNotIn("全量微调", meta["model_name"])


if __name__ == "__main__":
    unittest.main()
