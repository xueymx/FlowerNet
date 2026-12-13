from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from dataset import CLASSES, CLASSES_ZH, IMAGE_SIZE

MODEL_VERSIONS = {"resnet18": "resnet18-v1", "custom_cnn": "cnn-v1"}
CRITICAL_META_FIELDS = (
    "arch",
    "model_version",
    "classes",
    "classes_zh",
    "image_size",
    "num_classes",
    "normalize",
)


def build_resnet18(
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build ResNet18 with an ImageNet backbone and a five-class head."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")
    return model


class BaselineCNN(nn.Module):
    """Small comparison model used by the from-scratch baseline."""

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


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_meta(meta: dict[str, Any]) -> None:
    classes = meta.get("classes", list(CLASSES))
    if not isinstance(classes, list) or not classes or not all(isinstance(item, str) for item in classes):
        raise ValueError("checkpoint meta.classes 必须是非空字符串列表")
    if len(set(classes)) != len(classes):
        raise ValueError("checkpoint meta.classes 存在重复类别")
    num_classes = meta.get("num_classes", len(classes))
    if num_classes != len(classes):
        raise ValueError("checkpoint meta.num_classes 与 classes 数量不一致")
    image_size = meta.get("image_size", IMAGE_SIZE)
    if not isinstance(image_size, int) or not 16 <= image_size <= 8192:
        raise ValueError("checkpoint meta.image_size 不合法")
    normalize = meta.get("normalize", {})
    if not isinstance(normalize, dict):
        raise ValueError("checkpoint meta.normalize 必须是对象")
    for key in ("mean", "std"):
        values = normalize.get(key)
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(f"checkpoint meta.normalize.{key} 必须是三个数字")


def _load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"找不到模型权重 {checkpoint_path}，请先运行 python src/train.py")
    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception as exc:
        raise ValueError(f"无法安全加载 checkpoint {checkpoint_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("checkpoint 必须是包含 state_dict/meta 的字典")
    state_dict = payload.get("state_dict", payload if all(torch.is_tensor(v) for v in payload.values()) else None)
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("checkpoint 缺少非空 state_dict")
    if not all(torch.is_tensor(value) for value in state_dict.values()):
        raise ValueError("checkpoint state_dict 只能包含张量")
    meta = payload.get("meta", {})
    if not isinstance(meta, dict):
        raise ValueError("checkpoint meta 必须是对象")
    _validate_meta(meta)
    return state_dict, meta


def validate_meta_compatibility(checkpoint_meta: dict[str, Any], config_meta: dict[str, Any]) -> None:
    """Reject a config that would change labels, preprocessing, or model semantics."""
    for field in CRITICAL_META_FIELDS:
        if field not in config_meta:
            continue
        if config_meta[field] != checkpoint_meta.get(field, config_meta[field]):
            raise ValueError(f"model_config 与 checkpoint 的 {field} 不一致")
    config_classes = config_meta.get("classes")
    if config_classes is not None and len(config_classes) != len(checkpoint_meta.get("classes", config_classes)):
        raise ValueError("model_config 与 checkpoint 的类别数量不一致")


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict(), "meta": meta}
    torch.save(payload, path)


def read_meta(path: str | Path) -> dict[str, Any]:
    _, meta = _load_checkpoint(path, device="cpu")
    return meta


def load_model(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
    num_classes: int | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    state_dict, meta = _load_checkpoint(checkpoint_path, device=device)
    arch = meta.get("arch", "resnet18")
    classes = meta.get("classes", list(CLASSES))
    if num_classes is None:
        num_classes = len(classes)
    if num_classes != len(classes):
        raise ValueError("checkpoint 的 num_classes 与类别列表不一致")

    model = build_model(arch, num_classes=num_classes, pretrained=False)
    try:
        model.load_state_dict(state_dict)
    except Exception as exc:
        raise ValueError(f"checkpoint state_dict 与 {arch} 结构不匹配: {exc}") from exc
    model.to(device)
    model.eval()
    return model, meta


def default_meta(
    arch: str = "resnet18",
    image_size: int = IMAGE_SIZE,
    metrics: dict[str, float] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    extra = extra or {}
    freeze_backbone = bool(extra.get("freeze_backbone", False))
    if arch == "resnet18":
        strategy = "冻结主干线性探针" if freeze_backbone else "全量微调"
        model_name = f"ResNet18（ImageNet 预训练，{strategy}）"
    else:
        model_name = "四层卷积网络（从零训练）"
    meta: dict[str, Any] = {
        "arch": arch,
        "model_name": model_name,
        "model_version": MODEL_VERSIONS.get(arch, f"{arch}-v1"),
        "classes": list(CLASSES),
        "classes_zh": dict(CLASSES_ZH),
        "image_size": image_size,
        "num_classes": len(CLASSES),
        "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
    }
    if metrics:
        meta["metrics"] = metrics
    meta.update(extra)
    return meta


def write_model_config(path: str | Path, meta: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
