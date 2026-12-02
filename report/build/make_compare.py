"""生成报告用的实验对比图：最终指标柱状图 + 验证集 F1 曲线。

产出的两张对比图写入 report/figures/，供报告第 7 章引用。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluate import configure_cjk_font  # noqa: E402

configure_cjk_font()

EXPERIMENTS = [
    ("E1", "自定义 CNN", "e1_cnn", "#8FA9BC"),
    ("E2", "ResNet18 冻结主干", "e2_frozen", "#E0A020"),
    ("E3", "ResNet18 全量微调", "e3_finetune", "#1565C0"),
]


def load_metrics() -> list[dict]:
    rows = []
    for tag, label, folder, color in EXPERIMENTS:
        path = ROOT / "report" / "metrics" / folder / "metrics_test.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"tag": tag, "label": label, "color": color, **data})
    return rows


def plot_bars(rows: list[dict], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.5), dpi=160)
    keys = [("accuracy", "准确率"), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1")]
    width = 0.25
    positions = range(len(keys))

    for index, row in enumerate(rows):
        values = [row[k] * 100 for k, _ in keys]
        bars = ax.bar([p + (index - 1) * width for p in positions], values, width,
                      label=f"{row['tag']} {row['label']}", color=row["color"])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8, f"{value:.1f}",
                    ha="center", va="bottom", fontsize=9)

    ax.set_xticks(list(positions), [label for _, label in keys])
    ax.set_ylim(60, 105)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("三组实验测试集指标对比（n=548）", fontsize=12, pad=12)
    ax.legend(frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_curves(out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), dpi=160)
    for tag, label, run, color in [
        ("E1", "自定义 CNN", "baseline_cnn_lr1e-3", "#8FA9BC"),
        ("E2", "ResNet18 冻结主干", "resnet18_frozen_lr1e-3", "#E0A020"),
        ("E3", "ResNet18 全量微调", "resnet18_finetune_lr3e-4", "#1565C0"),
    ]:
        path = ROOT / "runs" / run / "history.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
        epochs = [int(r["epoch"]) for r in history]

        axes[0].plot(epochs, [float(r["val_f1_macro"]) for r in history],
                     marker="o", markersize=3, color=color, label=f"{tag} {label}")
        axes[1].plot(epochs, [float(r["val_loss"]) for r in history],
                     marker="o", markersize=3, color=color, label=f"{tag} {label}")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("验证集 Macro-F1")
    axes[0].set_title("验证集 F1 收敛过程")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("验证集 Loss")
    axes[1].set_title("验证集 Loss 变化")
    for ax in axes:
        ax.grid(alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    rows = load_metrics()
    out_dir = ROOT / "report" / "figures"
    plot_bars(rows, out_dir / "compare_test_metrics.png")
    plot_curves(out_dir / "compare_val_curves.png")
    print("已生成：")
    print(f"  {out_dir / 'compare_test_metrics.png'}")
    print(f"  {out_dir / 'compare_val_curves.png'}")
    for row in rows:
        print(f"  {row['tag']}  acc={row['accuracy']:.4f}  macroF1={row['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
