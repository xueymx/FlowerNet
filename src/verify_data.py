from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES, resolve_image_root  # noqa: E402
from prepare_data import phash  # noqa: E402


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _safe_relpath(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"manifest relpath 越界: {value}")
    return path


def verify(data_dir: Path, deep: bool = False, sample_size: int = 32) -> dict[str, int]:
    manifest_path = data_dir / "dataset_manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("dataset_manifest.csv 为空")

    required = {"relpath", "label", "split", "phash", "sha256", "width", "height"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"manifest 缺少字段: {sorted(missing)}")

    relpaths: set[str] = set()
    hash_splits: dict[str, set[str]] = defaultdict(set)
    split_counts: Counter[str] = Counter()
    class_split_counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        relpath = _safe_relpath(row["relpath"]).as_posix()
        if relpath in relpaths:
            raise ValueError(f"manifest relpath 重复: {relpath}")
        relpaths.add(relpath)
        if row["label"] not in CLASSES:
            raise ValueError(f"未知类别: {row['label']}")
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"未知 split: {row['split']}")
        if len(row["phash"]) != 16:
            raise ValueError(f"pHash 格式错误: {row['phash']}")
        hash_splits[row["phash"]].add(row["split"])
        if len(row["sha256"]) != 64:
            raise ValueError("SHA-256 格式错误: " + row["sha256"])
        split_counts[row["split"]] += 1
        class_split_counts[(row["label"], row["split"])] += 1

    cross_split = [value for value, splits in hash_splits.items() if len(splits) > 1]
    if cross_split:
        raise ValueError(f"发现精确 pHash 跨集合泄漏: {cross_split[:5]}")
    for label in CLASSES:
        for split in ("train", "val", "test"):
            if class_split_counts[(label, split)] == 0:
                raise ValueError(f"类别 {label} 在 {split} 中没有样本")

    summary_path = data_dir / "prepare_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = summary.get("splits")
        if expected and expected != dict(split_counts):
            raise ValueError(f"prepare_summary 与 manifest 划分数量不一致: {expected} != {dict(split_counts)}")

    image_root = resolve_image_root(data_dir)
    ordered = sorted(rows, key=lambda row: row["relpath"])
    if deep:
        checked_hashes = ordered
    else:
        last = len(ordered) - 1
        indexes = [round(i * last / max(sample_size - 1, 1)) for i in range(min(sample_size, len(ordered)))]
        checked_hashes = [ordered[index] for index in indexes]
    for row in checked_hashes:
        image_path = image_root / _safe_relpath(row["relpath"])
        if not image_path.is_file():
            raise FileNotFoundError(f"manifest 图片缺失: {image_path}")
        actual_sha256 = _sha256_file(image_path)
        if actual_sha256 != row["sha256"]:
            raise ValueError("图片 SHA-256 与 manifest 不一致: " + row["relpath"])
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            if list(image.size) != [int(row["width"]), int(row["height"])]:
                raise ValueError(f"图片尺寸与 manifest 不一致: {row['relpath']}")
            actual_hash = f"{int(''.join('1' if bit else '0' for bit in phash(image_path)), 2):016x}"
        if actual_hash != row["phash"]:
            raise ValueError(f"图片 pHash 与 manifest 不一致: {row['relpath']}")

    return {
        "rows": len(rows),
        "train": split_counts["train"],
        "val": split_counts["val"],
        "test": split_counts["test"],
        "hashes_checked": len(checked_hashes),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="验证数据清单与图片的一致性")
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--deep", action="store_true", help="重新计算全部图片的 pHash")
    parser.add_argument("--sample-size", type=int, default=32)
    args = parser.parse_args(argv)
    try:
        result = verify(args.data, deep=args.deep, sample_size=args.sample_size)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"[error] 数据完整性校验失败: {exc}")
        return 2
    mode = "深度" if args.deep else "抽样"
    print(f"[OK] {mode}校验通过: {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
