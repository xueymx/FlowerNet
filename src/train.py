"""训练主程序：训练、验证、按 Macro-F1 选模、写 TensorBoard 日志。

选模判据用验证集 Macro-F1 而不是准确率。五类样本量不等（dandelion 最多、
sunflower 最少），准确率会被大类别带偏；Macro-F1 对每类等权，
小类别掉分时能立刻反映出来。

用法：
    python src/train.py --arch resnet18 --epochs 20 --run-name resnet18_finetune_lr3e-4
    python src/train.py --arch resnet18 --freeze --lr 1e-3 --run-name resnet18_frozen_lr1e-3
    python src/train.py --arch custom_cnn --image-size 128 --lr 1e-3 --run-name baseline_cnn_lr1e-3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import (  # noqa: E402
    CLASSES,
    CLASSES_ZH,
    IMAGE_SIZE,
    collect_samples,
    make_loader,
    read_manifest,
    resolve_image_root,
    split_counts,
)
from model import (  # noqa: E402
    build_model,
    count_parameters,
    default_meta,
    save_checkpoint,
    write_model_config,
)


def set_seed(seed: int) -> None:
    """四处随机源统一，否则同一份代码两次运行结果不可比。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(prefer: str = "auto") -> torch.device:
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, device, optimizer=None, desc="", frozen_backbone=False) -> tuple[float, float, np.ndarray, np.ndarray]:
    """跑一轮。optimizer 为 None 时是验证模式，不更新参数。"""
    training = optimizer is not None
    model.train(training)

    if training and frozen_backbone:
        # 冻结主干时 BN 层也保持在 eval：否则会用当前 batch 的均值方差
        # 覆盖 ImageNet 的统计量，冻结就失去了「复用预训练特征」的意义。
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    started = time.time()
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        preds = logits.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        total_correct += (preds == labels).sum().item()
        total_count += labels.size(0)
        all_preds.append(preds.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

        if step % 20 == 0 or step == len(loader):
            speed = total_count / max(time.time() - started, 1e-6)
            print(
                f"\r    {desc} [{step}/{len(loader)}] "
                f"loss={total_loss / total_count:.4f} "
                f"acc={total_correct / total_count:.4f} "
                f"{speed:.0f} img/s",
                end="",
                flush=True,
            )

    print()
    preds_array = np.concatenate(all_preds) if all_preds else np.array([])
    labels_array = np.concatenate(all_labels) if all_labels else np.array([])
    return total_loss / max(total_count, 1), total_correct / max(total_count, 1), preds_array, labels_array


def save_history_csv(path: Path, history: list[dict]) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="花卉识别模型训练")
    parser.add_argument("--data", type=Path, default=Path("dataset"), help="数据根目录（含 manifest）")
    parser.add_argument("--images", type=Path, default=None, help="原始图片根目录，缺省从 prepare_summary.json 推断")
    parser.add_argument("--manifest", type=Path, default=None, help="清单路径，默认 <data>/dataset_manifest.csv")
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "custom_cnn"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--image-size", type=int, default=None, help="缺省 resnet18 用 224，custom_cnn 用 128")
    parser.add_argument("--freeze", action="store_true", help="冻结主干，仅训练分类头")
    parser.add_argument("--no-pretrained", action="store_true", help="不使用 ImageNet 预训练权重")
    parser.add_argument("--run-name", default=None, help="runs/ 下的实验目录名")
    parser.add_argument("--run-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("models/best_model.pth"))
    parser.add_argument("--config", type=Path, default=None, help="元信息输出路径，缺省与权重同目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0, help="Windows 上多进程 IPC 开销大，实测 0 最快")
    parser.add_argument("--threads", type=int, default=0, help="CPU 线程数，0 表示按模型自动选择")
    args = parser.parse_args(argv)

    data_root = args.data
    manifest_path = args.manifest or (data_root / "dataset_manifest.csv")
    image_root = resolve_image_root(data_root, args.images)
    image_size = args.image_size or (128 if args.arch == "custom_cnn" else IMAGE_SIZE)

    # 默认配置文件名跟着 --out 走：best_model.pth 对应部署用的 model_config.json，
    # 其余实验对应同名 json。否则跑 E1/E2 时会把部署配置覆盖成 cnn/128，
    # 服务端按 128 做预处理却加载 224 的权重，指标会莫名其妙地掉一大截。
    out_path = Path(args.out)
    if out_path.name == "best_model.pth":
        default_config = out_path.parent / "model_config.json"
    else:
        default_config = out_path.with_suffix(".json")
    config_path = args.config or default_config
    run_name = args.run_name or f"{args.arch}_{'frozen' if args.freeze else 'finetune'}_lr{args.lr:g}"
    run_dir = args.run_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = pick_device(args.device)

    # 线程数按模型区分，来自实测而非拍脑袋：
    # 小卷积网络（自定义 CNN）张量小、并行度高，16 线程比 8 线程快 48%；
    # ResNet18 在 8 线程时最优，线程再多会因同步开销反而变慢。
    threads = args.threads or (16 if args.arch == "custom_cnn" else 8)
    threads = min(threads, os.cpu_count() or threads)
    if device.type == "cpu":
        torch.set_num_threads(threads)

    rows = read_manifest(manifest_path)
    train_samples = collect_samples(rows, "train")
    val_samples = collect_samples(rows, "val")
    test_samples = collect_samples(rows, "test")
    if not train_samples or not val_samples:
        print("[error] 训练集或验证集为空，请检查 manifest")
        return 2

    print("=" * 72)
    print(f"实验        : {run_name}")
    print(f"数据清单    : {manifest_path}  {split_counts(rows)}")
    print(f"图片根目录  : {image_root}")
    print(f"模型 / 设备 : {args.arch} / {device}（{torch.get_num_threads()} 线程）")
    print(f"输入尺寸    : {image_size}  batch={args.batch_size}  epochs={args.epochs}")
    print(f"优化器      : AdamW lr={args.lr} wd={args.weight_decay} + CosineAnnealingLR")
    print(f"选模判据    : 验证集 Macro-F1")
    print("=" * 72)

    train_loader = make_loader(
        image_root, train_samples, train=True, batch_size=args.batch_size,
        num_workers=args.num_workers, image_size=image_size,
    )
    val_loader = make_loader(
        image_root, val_samples, train=False, batch_size=args.batch_size,
        num_workers=args.num_workers, image_size=image_size,
    )

    model = build_model(
        args.arch,
        num_classes=len(CLASSES),
        pretrained=not args.no_pretrained and args.arch == "resnet18",
        freeze_backbone=args.freeze,
    ).to(device)

    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)
    print(f"参数量      : {total_params:,}（可训练 {trainable_params:,}）")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    writer = SummaryWriter(log_dir=str(run_dir))
    # 记录超参数，TensorBoard 的 HPARAMS 页可直接对比不同实验
    writer.add_text(
        "config",
        f"arch={args.arch} lr={args.lr} bs={args.batch_size} epochs={args.epochs} "
        f"freeze={args.freeze} image_size={image_size} seed={args.seed} "
        f"label_smoothing={args.label_smoothing}",
        0,
    )
    sample_images, _ = next(iter(train_loader))
    writer.add_image("batch/train_samples", make_grid(sample_images[:16], nrow=8, normalize=True), 0)

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}

    for epoch in range(1, args.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch}/{args.epochs}  lr={current_lr:.2e}")

        train_loss, train_acc, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer, desc="train",
            frozen_backbone=args.freeze,
        )
        val_loss, val_acc, val_preds, val_labels = run_epoch(
            model, val_loader, criterion, device, None, desc="val  "
        )
        val_f1 = f1_score(val_labels, val_preds, average="macro", zero_division=0)
        scheduler.step()

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)
        writer.add_scalar("F1/val_macro", val_f1, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "val_f1_macro": round(float(val_f1), 6),
            "lr": current_lr,
        }
        history.append(record)
        print(
            f"    -> train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = float(val_f1)
            best_epoch = epoch
            best_metrics = {
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "val_f1_macro": round(float(val_f1), 6),
            }
            meta = default_meta(
                arch=args.arch,
                image_size=image_size,
                metrics=best_metrics,
                extra={
                    "trained_at": datetime.now().isoformat(timespec="seconds"),
                    "run_name": run_name,
                    "epochs_planned": args.epochs,
                    "best_epoch": best_epoch,
                    "lr": args.lr,
                    "batch_size": args.batch_size,
                    "freeze_backbone": bool(args.freeze),
                    "seed": args.seed,
                    "train_size": len(train_samples),
                    "val_size": len(val_samples),
                    "test_size": len(test_samples),
                    "params": total_params,
                },
            )
            save_checkpoint(args.out, model, meta)
            print(f"    ** 验证 Macro-F1 提升到 {best_f1:.4f}，已保存 {args.out}")

    writer.close()
    save_history_csv(run_dir / "history.csv", history)
    (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    # 用最优点重新载入再写一次 config，确保 json 与权重严格对应
    final_meta = default_meta(
        arch=args.arch,
        image_size=image_size,
        metrics=best_metrics,
        extra={
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "run_name": run_name,
            "epochs_planned": args.epochs,
            "best_epoch": best_epoch,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "freeze_backbone": bool(args.freeze),
            "seed": args.seed,
            "train_size": len(train_samples),
            "val_size": len(val_samples),
            "test_size": len(test_samples),
            "params": total_params,
        },
    )
    write_model_config(config_path, final_meta)

    print("\n" + "=" * 72)
    print(f"训练完成  最佳 epoch = {best_epoch}，验证 Macro-F1 = {best_f1:.4f}")
    print(f"权重      : {args.out}")
    print(f"配置      : {config_path}")
    print(f"TensorBoard 日志 : {run_dir}")
    print(f"查看曲线  : tensorboard --logdir runs")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
