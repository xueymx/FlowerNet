from __future__ import annotations

import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import CLASSES  # noqa: E402
from prepare_data import phash  # noqa: E402
from verify_data import verify  # noqa: E402


class DataIntegrityTests(unittest.TestCase):
    def test_manifest_and_images_can_be_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "dataset"
            image_root = data_dir / "flowers"
            rows = []
            colors = [
                (240, 20, 20), (20, 240, 20), (20, 20, 240), (240, 220, 20), (220, 20, 220),
                (200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 180, 40), (180, 40, 200),
                (160, 60, 60), (60, 160, 60), (60, 60, 160), (160, 140, 60), (140, 60, 160),
            ]
            index = 0
            for label in CLASSES:
                for split in ("train", "val", "test"):
                    path = image_root / label / f"{label}_{split}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    value = index + 1
                    pixels = []
                    for _ in range(64 * 64 * 3):
                        value = (1664525 * value + 1013904223) & 0xFFFFFFFF
                        pixels.append(value >> 24)
                    Image.frombytes("RGB", (64, 64), bytes(pixels)).save(path)
                    rows.append({
                        "relpath": path.relative_to(image_root).as_posix(),
                        "label": label,
                        "label_zh": label,
                        "split": split,
                        "phash": f"{int(''.join('1' if bit else '0' for bit in phash(path)), 2):016x}",
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "width": "64",
                        "height": "64",
                    })
                    index += 1

            data_dir.mkdir(parents=True, exist_ok=True)
            with (data_dir / "dataset_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            result = verify(data_dir, deep=True)
            self.assertEqual(result["rows"], 15)
            self.assertEqual(result["hashes_checked"], 15)

    def test_cross_split_duplicate_hash_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "dataset"
            image_root = data_dir / "flowers"
            data_dir.mkdir(parents=True)
            rows = []
            for label in CLASSES:
                for split in ("train", "val", "test"):
                    path = image_root / label / f"{label}_{split}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (12, 10), (128, 128, 128)).save(path)
                    rows.append({
                        "relpath": path.relative_to(image_root).as_posix(),
                        "label": label,
                        "label_zh": label,
                        "split": split,
                        "phash": "0123456789abcdef",
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "width": "64",
                        "height": "64",
                    })
            with (data_dir / "dataset_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                verify(data_dir, deep=False, sample_size=1)


if __name__ == "__main__":
    unittest.main()
