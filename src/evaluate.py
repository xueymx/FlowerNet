"""独立评估：在测试集上算指标、画混淆矩阵、导出错误样本清单。

只读 models/best_model.pth 与 dataset_manifest.csv，不参与训练，
保证报告里的数字来自一次干净的、可复现的前向过程。

用法：
    python src/evaluate.py --split test
    python src/evaluate.py --split val --model models/best_model.pth
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))

matplotlib.use("Agg")  # 无界面环境必须，否则 matplotlib 会尝试连显示服务
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from dataset import (  # noqa: E402
    CLASSES,
    CLASSES_ZH,
    collect_samples,
    make_loader,
    read_manifest,
    resolve_image_root,
)
from model import load_model  # noqa: E402

# 中文字体候选：matplotlib 默认的 DejaVu Sans 不含汉字，
# 不设置的话混淆矩阵里的「雏菊」「郁金香」会全部变成方框。
CJK_FONT_CANDIDATES = (
    "Microsoft YaHei",
    "SimHei",
    "Source Han Sans CN",
    "Noto Sans CJK SC",
    "PingFang SC",
    "Heiti SC",
    "WenQuanYi Zen Hei",
)


def configure_cjk_font() -> str | None:
    """挑选一个可用中文字体，找不到则退回默认并提示。"""
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in CJK_FONT_CANDIDATES:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    print("[warn] 系统未找到中文字体，图表中的中文会显示为方框；可安装 SimHei 或 Microsoft YaHei")
    return None


def plot_confusion(matrix: np.ndarray, labels_zh: list[str], out_path: Path, title: str) -> None:
    """混淆矩阵热力图。中文标签直接写在刻度上，报告里一眼能看出错在哪两类之间。"""
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=160)
    im = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(len(labels_zh)), labels_zh, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(labels_zh)), labels_zh, fontsize=10)
    ax.set_xlabel("预测类别", fontsize=11)
    ax.set_ylabel("真实类别", fontsize=11)
    ax.set_title(title, fontsize=12, pad=12)

    threshold = matrix.max() / 2.0 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center", va="center", fontsize=10,
                color="white" if matrix[i, j] > threshold else "#1f2933",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="花卉识别模型评估")
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--images", type=Path, default=None, help="原始图片根目录")
    parser.add_argument("--model", type=Path, default=Path("models/best_model.pth"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("report/metrics"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    manifest_path = args.manifest or (args.data / "dataset_manifest.csv")
    font_name = configure_cjk_font()
    if font_name:
        print(f"图表字体：{font_name}")
    image_root = resolve_image_root(args.data, args.images)
    rows = read_manifest(manifest_path)
    samples = collect_samples(rows, args.split)
    if not samples:
        print(f"[error] split={args.split} 没有样本")
        return 2

    model, meta = load_model(args.model, device=args.device)
    image_size = int(meta.get("image_size", 224))
    model.eval()

    loader = make_loader(
        image_root, samples, train=False, batch_size=args.batch_size,
        image_size=image_size, shuffle=False,
    )

    preds: list[int] = []
    labels: list[int] = []
    confidences: list[float] = []

    print(f"评估 {args.split} 集，共 {len(samples)} 张，模型 {args.model.name}")
    with torch.no_grad():
        for step, (images, targets) in enumerate(loader, start=1):
            logits = model(images.to(args.device))
            probs = torch.softmax(logits, dim=1)
            top_prob, top_idx = probs.max(dim=1)
            preds.extend(top_idx.cpu().tolist())
            labels.extend(targets.tolist())
            confidences.extend(top_prob.cpu().tolist())
            print(f"\r  [{step}/{len(loader)}]", end="", flush=True)
    print()

    labels_array = np.array(labels)
    preds_array = np.array(preds)
    accuracy = float((labels_array == preds_array).mean())
    macro_f1 = float(f1_score(labels_array, preds_array, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels_array, preds_array, average="weighted", zero_division=0))

    precision, recall, f1, support = precision_recall_fscore_support(
        labels_array, preds_array, labels=list(range(len(CLASSES))), zero_division=0
    )

    args.out.mkdir(parents=True, exist_ok=True)

    # 1) 逐类指标表
    with (args.out / f"per_class_{args.split}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["类别", "英文", "precision", "recall", "f1", "support"])
        for index, name in enumerate(CLASSES):
            writer.writerow([
                CLASSES_ZH[name], name,
                round(float(precision[index]), 4),
                round(float(recall[index]), 4),
                round(float(f1[index]), 4),
                int(support[index]),
            ])
        writer.writerow(["macro avg", "", round(float(np.mean(precision)), 4),
                         round(float(np.mean(recall)), 4), round(macro_f1, 4), len(labels)])

    # 2) 混淆矩阵（CSV + PNG）
    matrix = confusion_matrix(labels_array, preds_array, labels=list(range(len(CLASSES))))
    with (args.out / f"confusion_matrix_{args.split}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["真实\\预测"] + [CLASSES_ZH[name] for name in CLASSES])
        for index, name in enumerate(CLASSES):
            writer.writerow([CLASSES_ZH[name]] + matrix[index].tolist())
    plot_confusion(
        matrix,
        [CLASSES_ZH[name] for name in CLASSES],
        args.out / f"confusion_matrix_{args.split}.png",
        f"混淆矩阵 · {args.split} 集（n={len(labels)}，准确率 {accuracy:.2%}）",
    )

    # 3) 逐样本预测与错误清单，供报告直接引用真实预测结果
    prediction_rows = [
        {
            "relpath": samples[i][0],
            "真实": CLASSES_ZH[CLASSES[labels_array[i]]],
            "预测": CLASSES_ZH[CLASSES[preds_array[i]]],
            "真实类别": CLASSES[labels_array[i]],
            "预测类别": CLASSES[preds_array[i]],
            "置信度": round(confidences[i], 4),
            "是否正确": labels_array[i] == preds_array[i],
        }
        for i in range(len(labels_array))
    ]
    with (args.out / f"predictions_{args.split}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)

    error_rows = [row for row in prediction_rows if not row["是否正确"]]
    with (args.out / f"errors_{args.split}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relpath", "真实", "预测", "置信度"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in ("relpath", "真实", "预测", "置信度")} for row in error_rows)
    metrics = {
        "split": args.split,
        "model": str(args.model),
        "model_version": meta.get("model_version"),
        "arch": meta.get("arch"),
        "samples": int(len(labels)),
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "per_class": {
            CLASSES[i]: {
                "label_zh": CLASSES_ZH[CLASSES[i]],
                "precision": round(float(precision[i]), 6),
                "recall": round(float(recall[i]), 6),
                "f1": round(float(f1[i]), 6),
                "support": int(support[i]),
            }
            for i in range(len(CLASSES))
        },
        "confusion_matrix": matrix.tolist(),
        "errors": len(error_rows),
    }
    (args.out / f"metrics_{args.split}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 68)
    print(classification_report(labels_array, preds_array, target_names=list(CLASSES), digits=4, zero_division=0))
    print(f"准确率 {accuracy:.4f} | Macro-F1 {macro_f1:.4f} | Weighted-F1 {weighted_f1:.4f} | 错分 {len(error_rows)} 张")
    print(f"产物目录：{args.out}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
