from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from app import _infer  # noqa: E402
from model import BaselineCNN, default_meta  # noqa: E402
from predict import predict_image  # noqa: E402


class InferenceContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = BaselineCNN().eval()
        self.meta = default_meta("custom_cnn", image_size=128)

    def _image_bytes(self) -> bytes:
        output = io.BytesIO()
        Image.new("RGB", (32, 32), (220, 30, 80)).save(output, format="PNG")
        return output.getvalue()

    def test_api_inference_returns_complete_contract(self) -> None:
        import app

        app.state.clear()
        app.state.update({
            "model": self.model,
            "meta": self.meta,
            "device": "cpu",
            "transform": __import__("dataset").build_transforms(False, 128),
            "classes": self.meta["classes"],
            "classes_zh": self.meta["classes_zh"],
            "image_size": 128,
        })
        try:
            result = _infer(self._image_bytes())
        finally:
            app.state.clear()

        expected = {
            "prediction", "label_zh", "confidence", "top3", "probabilities",
            "low_confidence", "latency_ms", "model_version", "model_name", "image_size",
        }
        self.assertEqual(set(result), expected)
        self.assertEqual(len(result["probabilities"]), 5)
        self.assertEqual(len(result["top3"]), 3)

    def test_cli_prediction_matches_api_semantics(self) -> None:
        with __import__("tempfile").TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.png"
            Image.new("RGB", (32, 32), (30, 180, 90)).save(path)
            result = predict_image(self.model, self.meta, path, topk=3)

        self.assertEqual(len(result["probabilities"]), 5)
        self.assertIn("low_confidence", result)
        self.assertEqual(result["image_size"], 128)
        self.assertEqual(result["model_name"], self.meta["model_name"])


if __name__ == "__main__":
    unittest.main()
