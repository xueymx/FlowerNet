"""数据集与预处理定义。

训练、评估、推理三处共用本文件，是避免「训练 91%、推理 60%」这类
预处理漂移的唯一可靠做法：只要有一处自己重写 transforms，尺寸、插值、
归一化均值就迟早会对不上。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# 类别顺序一经确定不得改动：它决定了模型输出层的下标含义，
# 也决定了 models/model_config.json 里 classes 字段的顺序。
CLASSES: tuple[str, ...] = ("daisy", "dandelion", "rose", "sunflower", "tulip")

CLASSES_ZH: dict[str, str] = {
    "daisy": "雏菊",
    "dandelion": "蒲公英",
    "rose": "玫瑰",
    "sunflower": "向日葵",
    "tulip": "郁金香",
}

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 测试集/验证集缩放规则：短边先缩到 256，再中心裁 224，
# 保证与训练时的 RandomResizedCrop 输出同尺寸但不受随机性影响。
RESIZE_RATIO = 256 / 224


def build_transforms(train: bool, image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """返回训练或评估用的预处理流水线。

    训练侧增强的强度是刻意保守的：花卉识别的主要难度在颜色与花瓣形状，
    过强的 ColorJitter 会破坏「雏菊白、向日葵黄」这类判别性线索。
    """
    resize_to = int(round(image_size * RESIZE_RATIO))
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.85, 1.18)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(resize_to, antialias=True),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class FlowerDataset(Dataset):
    """按 manifest 读取样本，返回 (float32 CHW 张量, 类别下标)。"""

    def __init__(
        self,
        root: str | Path,
        samples: Sequence[tuple[str, int]],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.root = Path(root)
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rel_path, label = self.samples[index]
        image_path = self.root / rel_path
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def read_manifest(manifest_path: str | Path) -> list[dict[str, str]]:
    """读取 dataset_manifest.csv，返回原始行列表。"""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"找不到数据清单 {manifest_path}。\n"
            "请先执行：python src/prepare_data.py --raw dataset/flowers"
        )
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def collect_samples(
    rows: Iterable[dict[str, str]],
    split: str | None = None,
    class_names: Sequence[str] = CLASSES,
) -> list[tuple[str, int]]:
    """把清单行转成 (相对路径, 类别下标)，可按 split 过滤。"""
    index_of = {name: i for i, name in enumerate(class_names)}
    samples: list[tuple[str, int]] = []
    for row in rows:
        if split is not None and row.get("split") != split:
            continue
        label = row["label"]
        if label not in index_of:
            raise ValueError(f"清单中出现未知类别 {label!r}，已知类别为 {list(class_names)}")
        samples.append((row["relpath"], index_of[label]))
    return samples


def make_loader(
    root: str | Path,
    samples: Sequence[tuple[str, int]],
    train: bool,
    batch_size: int = 32,
    num_workers: int = 0,
    image_size: int = IMAGE_SIZE,
    shuffle: bool | None = None,
) -> torch.utils.data.DataLoader:
    """构造 DataLoader。

    Windows 上多进程 DataLoader 容易因句柄继承报错，默认 num_workers=0，
    本项目数据量下主进程读图完全够用。
    """
    dataset = FlowerDataset(root, samples, transform=build_transforms(train, image_size))
    if shuffle is None:
        shuffle = train
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def split_counts(rows: Iterable[dict[str, str]]) -> dict[str, int]:
    """统计各 split 的样本数，用于训练前的健全性输出。"""
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.get("split", "unknown")] = counts.get(row.get("split", "unknown"), 0) + 1
    return counts


def resolve_image_root(data_dir: str | Path, images: str | Path | None = None) -> Path:
    """定位图片根目录。

    manifest 里的 relpath 是相对「原始图片根目录」的（如 daisy/xxx.jpg），
    而不是相对 dataset/ 本身。这里按四级顺序解析，避免换机器或换目录后
    出现 FileNotFoundError：

        1. 显式传入的 --images
        2. prepare_summary.json 里的 raw_root_rel（相对项目根目录，跨机器可用）
        3. prepare_summary.json 里的 raw_root（本机绝对路径，换机器通常失效）
        4. dataset/flowers（默认约定）
    """
    if images is not None:
        root = Path(images)
        if not root.is_dir():
            raise FileNotFoundError(f"--images 指定的目录不存在：{root}")
        return root

    data_dir = Path(data_dir)
    summary_path = data_dir / "prepare_summary.json"
    if summary_path.exists():
        try:
            import json

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            # 相对路径优先：它跟着项目目录走，换机器、换盘符都不会失效
            for anchor in (data_dir.parent, Path.cwd()):
                recorded_rel = summary.get("raw_root_rel")
                if recorded_rel:
                    candidate = (anchor / recorded_rel).resolve()
                    if candidate.is_dir():
                        return candidate
            recorded = summary.get("raw_root")
            if recorded:
                candidate = Path(recorded)
                if candidate.is_dir():
                    return candidate
        except (json.JSONDecodeError, OSError):
            pass

    fallback = data_dir / "flowers"
    if fallback.is_dir():
        return fallback

    raise FileNotFoundError(
        f"无法确定图片根目录：{data_dir} 下既没有 prepare_summary.json 记录的 raw_root，"
        f"也没有 flowers/ 子目录。请用 --images 显式指定原始图片目录。"
    )
