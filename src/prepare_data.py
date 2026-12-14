"""数据准备：扫描原图、感知哈希去重、分层划分、生成 manifest 与样例。

对应方案 3.3 与 3.4 两节。核心目的是在训练之前就把「重复图片跨集合」
这种数据泄漏堵死——同一张图若同时出现在训练集和测试集，测试精度会虚高，
而且高得非常自然，事后极难发现。

用法：
    python src/prepare_data.py --raw dataset/flowers
    python src/prepare_data.py --raw dataset/flowers --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from dataset import CLASSES, CLASSES_ZH

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


# --------------------------------------------------------------------------- #
# 感知哈希
# --------------------------------------------------------------------------- #
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _dct_matrix(size: int) -> np.ndarray:
    """DCT-II 变换矩阵，用于可分离的二维 DCT。"""
    k = np.arange(size).reshape(-1, 1)
    n = np.arange(size).reshape(1, -1)
    return np.cos(np.pi * (2 * n + 1) * k / (2 * size))


def phash(path: Path, hash_size: int = 8, highfreq_factor: int = 4) -> np.ndarray:
    """计算 64 位感知哈希，返回 (hash_size**2,) 的布尔数组。

    不依赖 imagehash 库，直接按定义实现：灰度缩放 → 二维 DCT → 取左上低频块
    → 与中位数比较得到 0/1 位。低频块保留了图像的整体明暗结构，
    因此缩放、轻微压缩、重新编码都不会改变哈希。
    """
    side = hash_size * highfreq_factor
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L").resize((side, side), Image.LANCZOS)
        pixels = np.asarray(img, dtype=np.float32)

    matrix = _dct_matrix(side)
    coeffs = matrix @ pixels @ matrix.T

    low = coeffs[:hash_size, :hash_size].flatten()
    median = np.median(low[1:])  # 排除直流分量，它对整体亮度敏感
    return low > median


def hamming(bits_a: np.ndarray, bits_b: np.ndarray) -> int:
    return int(np.count_nonzero(bits_a != bits_b))


def deduplicate(items: list[dict], threshold: int) -> tuple[list[dict], list[dict]]:
    """按感知哈希去重，返回 (保留, 丢弃)。

    两两比对而不是只用精确哈希，是因为同一张图的缩略版本、轻微裁剪、
    二次压缩都会得到不同的精确哈希却仍然高度相似。
    """
    kept: list[dict] = []
    dropped: list[dict] = []
    kept_bits: list[np.ndarray] = []

    for item in items:
        duplicate_of = None
        for index, bits in enumerate(kept_bits):
            if hamming(item["bits"], bits) <= threshold:
                duplicate_of = kept[index]
                break
        if duplicate_of is None:
            kept.append(item)
            kept_bits.append(item["bits"])
        else:
            dropped.append({**item, "duplicate_of": duplicate_of["relpath"]})

    return kept, dropped


# --------------------------------------------------------------------------- #
# 扫描与划分
# --------------------------------------------------------------------------- #
# Kaggle / ModelScope 原始压缩包里后三类是复数目录名（roses、sunflowers、tulips），
# 项目内部（CLASSES、清单、前端）一律用单数，这里做一次名字兜底，免得只认单数就报错。
CLASS_DIR_ALIASES: dict[str, str] = {
    "rose": "roses",
    "sunflower": "sunflowers",
    "tulip": "tulips",
}


def class_dir(root: Path, name: str) -> Path:
    """返回某类别的实际目录，兼容 rose/roses 两种命名。"""
    direct = root / name
    if direct.is_dir():
        return direct
    alias = CLASS_DIR_ALIASES.get(name)
    if alias:
        alt = root / alias
        if alt.is_dir():
            return alt
    return direct


def locate_raw_dir(raw: Path) -> Path:
    """兼容两种解压结构：raw/<class>/*.jpg 或 raw/flowers/<class>/*.jpg。"""
    for root in (raw, raw / "flowers"):
        if all(class_dir(root, name).is_dir() for name in CLASSES):
            return root
    # 报错时把每一类实际张数列出来，否则只看到一句「找不到五个类别目录」无从下手
    lines = [f"在 {raw} 下找不到完整的五个类别目录。各类实际张数："]
    for name in CLASSES:
        directory = class_dir(raw, name)
        count = len(list(directory.glob("*.jpg"))) if directory.is_dir() else "目录不存在"
        lines.append(f"  {name:<10} {count}")
    lines.append(f"期望结构：{raw}/{'|'.join(CLASSES)}/...jpg")
    raise SystemExit("\n".join(lines))


def scan_images(root: Path) -> list[dict]:
    """遍历五类目录，读取尺寸与感知哈希。"""
    items: list[dict] = []
    for label in CLASSES:
        class_path = class_dir(root, label)
        files = sorted(
            p for p in class_path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not files:
            print(f"[warn] 类别 {label} 目录为空：{class_path}")
        for path in files:
            try:
                with Image.open(path) as img:
                    width, height = img.size
                bits = phash(path)
            except Exception as exc:  # noqa: BLE001 - 单张坏图不应中断整体流程
                print(f"[skip] 无法读取 {path.name}: {exc}")
                continue
            digest = _sha256_file(path)
            items.append(
                {
                    "relpath": path.relative_to(root).as_posix(),
                    "abspath": path,
                    "label": label,
                    "width": width,
                    "height": height,
                    "bits": bits,
                    "hash": f"{int(''.join('1' if b else '0' for b in bits), 2):016x}",
                    "sha256": digest,
                }
            )
    return items


def stratified_split(items: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    """按类别分层抽样，7:1.5:1.5，保证每个集合都含全部五类。"""
    rng = random.Random(seed)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_class[item["label"]].append(item)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for label in CLASSES:
        group = by_class[label][:]
        rng.shuffle(group)
        total = len(group)
        n_val = max(1, round(total * SPLIT_RATIOS["val"])) if total >= 3 else 0
        n_test = max(1, round(total * SPLIT_RATIOS["test"])) if total >= 3 else 0
        n_train = total - n_val - n_test
        if n_train <= 0:  # 极小样本兜底
            n_train, n_val, n_test = total, 0, 0
        splits["train"] += group[:n_train]
        splits["val"] += group[n_train : n_train + n_val]
        splits["test"] += group[n_train + n_val :]

    for name in splits:
        splits[name].sort(key=lambda row: (row["label"], row["relpath"]))
    return splits


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def write_manifest(path: Path, splits: dict[str, list[dict]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["relpath", "label", "label_zh", "split", "phash", "sha256", "width", "height"])
        for split_name in ("train", "val", "test"):
            for item in splits[split_name]:
                writer.writerow(
                    [
                        item["relpath"],
                        item["label"],
                        CLASSES_ZH[item["label"]],
                        split_name,
                        item["hash"],
                        item["sha256"],
                        item["width"],
                        item["height"],
                    ]
                )


def write_distribution(path: Path, splits: dict[str, list[dict]]) -> None:
    """类别 × 集合 的分布表，报告里的数据表直接引用它。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["类别", "训练集", "验证集", "测试集", "合计"])
        for label in CLASSES:
            row = [CLASSES_ZH[label]]
            subtotal = 0
            for split_name in ("train", "val", "test"):
                count = sum(1 for item in splits[split_name] if item["label"] == label)
                subtotal += count
                row.append(count)
            row.append(subtotal)
            writer.writerow(row)
        totals = ["合计"] + [len(splits[name]) for name in ("train", "val", "test")]
        totals.append(sum(totals[1:]))
        writer.writerow(totals)


def copy_samples(root: Path, splits: dict[str, list[dict]], out_dir: Path, count: int = 10) -> None:
    """从训练集抽 10 张做样例图，报告与 README 都用得上。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("sample_*"):
        stale.unlink()

    rng = random.Random(SEED)
    pool = splits["train"][:]
    rng.shuffle(pool)
    picked: list[dict] = []
    picked_paths: set[str] = set()
    seen: Counter = Counter()
    for item in pool:  # 先保证五类各一张
        if seen[item["label"]] == 0 and len(picked) < len(CLASSES):
            picked.append(item)
            picked_paths.add(item["relpath"])
            seen[item["label"]] += 1
    for item in pool:
        if len(picked) >= count:
            break
        # 用 relpath 判重：item 字典里含 numpy 数组，直接 in 比较会触发
        # "truth value of an array is ambiguous"
        if item["relpath"] not in picked_paths:
            picked.append(item)
            picked_paths.add(item["relpath"])
    for index, item in enumerate(picked[:count], start=1):
        target = out_dir / f"sample_{index:02d}_{item['label']}{Path(item['relpath']).suffix.lower()}"
        shutil.copy2(item["abspath"], target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="花卉数据集划分与去重")
    parser.add_argument("--raw", type=Path, default=Path("dataset/flowers"), help="原始图片根目录")
    parser.add_argument("--out", type=Path, default=Path("dataset"), help="清单输出目录")
    parser.add_argument("--phash-threshold", type=int, default=5, help="判为重复的汉明距离阈值")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    args = parser.parse_args(argv)

    if not args.raw.exists():
        print(f"[error] 原始数据目录不存在：{args.raw}")
        return 2

    raw_root = locate_raw_dir(args.raw)
    print(f"[1/4] 扫描图片：{raw_root}")
    items = scan_images(raw_root)
    if not items:
        print("[error] 未找到任何图片")
        return 2
    print(f"      共 {len(items)} 张，类别分布：{dict(Counter(i['label'] for i in items))}")

    print(f"[2/4] 感知哈希去重（汉明距离 ≤ {args.phash_threshold}）")
    kept, dropped = deduplicate(items, args.phash_threshold)
    print(f"      保留 {len(kept)} 张，去除 {len(dropped)} 张重复/近重复")
    if dropped:
        for row in dropped[:5]:
            print(f"        - {row['relpath']}  ≈  {row['duplicate_of']}")

    print(f"[3/4] 分层划分（7 : 1.5 : 1.5，seed={args.seed}）")
    splits = stratified_split(kept, args.seed)
    for name in ("train", "val", "test"):
        per_class = Counter(item["label"] for item in splits[name])
        print(f"      {name:<5} {len(splits[name]):>5} 张  {dict(per_class)}")

    if args.dry_run:
        print("[dry-run] 不写入任何文件")
        return 0

    print(f"[4/4] 写出清单与样例到 {args.out}")
    write_manifest(args.out / "dataset_manifest.csv", splits)
    write_distribution(args.out / "class_distribution.csv", splits)
    copy_samples(raw_root, splits, args.out / "samples", count=10)
    # raw_root 绝对路径换机器就失效，因此同时记一份相对项目根目录的写法，
    # 由 dataset.resolve_image_root 优先使用（见该函数的说明）。
    try:
        raw_rel: str | None = raw_root.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        raw_rel = None
    summary = {
        "raw_root": str(raw_root.resolve()),
        "raw_root_rel": raw_rel,
        "total_scanned": len(items),
        "kept": len(kept),
        "dropped_duplicates": len(dropped),
        "phash_threshold": args.phash_threshold,
        "seed": args.seed,
        "splits": {name: len(splits[name]) for name in ("train", "val", "test")},
        "classes": list(CLASSES),
    }
    (args.out / "prepare_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"      写出 {args.out / 'dataset_manifest.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
