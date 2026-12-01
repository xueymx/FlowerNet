"""模型结构定义，训练与推理共用同一份网络与元信息读写逻辑。

改动这里会同时影响训练、评估、部署三处，因此类别数、输入尺寸等
关键常量都从 dataset.py 与 model_config.json 读取，不在本文件里重复写死。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from dataset import CLASSES, CLASSES_ZH, IMAGE_SIZE

# 版本号随结构变化，前端读它来判断「模型是否被换过」
MODEL_VERSIONS = {"resnet18": "resnet18-v1", "custom_cnn": "cnn-v1"}


def build_resnet18(
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """ImageNet 预训练 ResNet18，替换分类头为 num_classes 类。

    freeze_backbone=True 时冻结除 fc 外的全部参数，对应实验矩阵中的 E2，
    用来量化「预训练特征 + 线性探针」与「全量微调」之间的差距。
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")
    return model


class BaselineCNN(nn.Module):
    """E1 对照实验用的四层卷积网络，输入 128×128。

    存在的意义不是拿高分，而是提供一个「从零训练」的参照系：
    如果它和迁移学习差距不明显，说明任务本身太简单或数据有泄漏。
    """

    def __init__(self, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 32),
            self._block(32, 64),
            self._block(64, 128),
            self._block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(
    arch: str = "resnet18",
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """按名字构造模型，train.py 与 app.py 走同一个入口。"""
    arch = arch.lower()
    if arch == "resnet18":
        return build_resnet18(num_classes, pretrained=pretrained, freeze_backbone=freeze_backbone)
    if arch in {"custom_cnn", "baseline_cnn", "cnn"}:
        return BaselineCNN(num_classes)
    raise ValueError(f"未知模型结构 {arch!r}，可选：resnet18、custom_cnn")


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    meta: dict[str, Any],
) -> None:
    """保存权重与元信息。

    元信息与权重存在同一个文件里，推理端就不需要额外猜测类别顺序，
    也就不会出现「模型学会了但标签对错位」这种最难查的错误。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict(), "meta": meta}
    torch.save(payload, path)


def read_meta(path: str | Path) -> dict[str, Any]:
    """只读 checkpoint 里的 meta，不加载权重，用于快速查看模型信息。"""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    return payload.get("meta", {})


def load_model(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
    num_classes: int | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """加载 checkpoint 并切到 eval 模式，返回 (model, meta)。"""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"找不到模型权重 {checkpoint_path}，请先运行 python src/train.py")

    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = payload.get("state_dict", payload)
    meta = payload.get("meta", {})

    arch = meta.get("arch", "resnet18")
    classes = meta.get("classes", list(CLASSES))
    if num_classes is None:
        num_classes = len(classes)

    model = build_model(arch, num_classes=num_classes, pretrained=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, meta


def default_meta(
    arch: str = "resnet18",
    image_size: int = IMAGE_SIZE,
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造写入 checkpoint 的标准元信息。"""
    meta: dict[str, Any] = {
        "arch": arch,
        "model_name": f"ResNet18（ImageNet 预训练，微调）" if arch == "resnet18" else "四层卷积网络（从零训练）",
        "model_version": MODEL_VERSIONS.get(arch, f"{arch}-v1"),
        "classes": list(CLASSES),
        "classes_zh": dict(CLASSES_ZH),
        "image_size": image_size,
        "num_classes": len(CLASSES),
        "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    }
    if metrics:
        meta["metrics"] = metrics
    if extra:
        meta.update(extra)
    return meta


def write_model_config(path: str | Path, meta: dict[str, Any]) -> None:
    """把元信息落成 models/model_config.json，供服务与前端读取。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
