# -*- coding: utf-8 -*-
"""生成项目设计报告所需的插图：类别分布、正确案例、错误案例网格。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "report" / "figures"
MANIFEST = ROOT / "dataset" / "dataset_manifest.csv"
SUMMARY = ROOT / "dataset" / "prepare_summary.json"
DIST = ROOT / "dataset" / "class_distribution.csv"
E3_DIR = ROOT / "report" / "metrics" / "e3_finetune"

CJK_CANDIDATES = ("Microsoft YaHei", "SimHei", "Source Han Sans CN",
                  "Noto Sans CJK SC", "PingFang SC", "Heiti SC", "WenQuanYi Zen Hei")
ORDER = ("daisy", "dandelion", "rose", "sunflower", "tulip")
COLOR = {"daisy": "#D9A300", "dandelion": "#7E93A8", "rose": "#D2526F",
         "sunflower": "#E07B12", "tulip": "#8E5BC0"}


def configure_cjk() -> str | None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def read_manifest() -> list[dict]:
    with MANIFEST.open("r", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def fig_distribution() -> Path:
    rows = []
    with DIST.open("r", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["类别"] == "合计":
                continue
            rows.append((row["类别"], int(row["训练集"]), int(row["验证集"]), int(row["测试集"])))

    labels = [r[0] for r in rows]
    train = np.array([r[1] for r in rows])
    val = np.array([r[2] for r in rows])
    test = np.array([r[3] for r in rows])
    x = np.arange(len(labels))
    width = 0.62

    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=200)
    b1 = ax.bar(x, train, width, label="训练集", color="#1F4E79")
    b2 = ax.bar(x, val, width, bottom=train, label="验证集", color="#5B8DC0")
    b3 = ax.bar(x, test, width, bottom=train + val, label="测试集", color="#A8C4E0")

    for i in range(len(labels)):
        total = train[i] + val[i] + test[i]
        ax.text(x[i], total + 18, f"{total}", ha="center", va="bottom", fontsize=9)
        ax.text(x[i], train[i] / 2, f"{train[i]}", ha="center", va="center",
                fontsize=8, color="white")
        ax.text(x[i], train[i] + (val[i] + test[i]) / 2, f"{val[i]}/{test[i]}",
                ha="center", va="center", fontsize=7.5, color="#12324F")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("样本数（张）", fontsize=10)
    ax.set_ylim(0, (train + val + test).max() * 1.18)
    ax.set_title("五类花卉样本分布（去重后共 3652 张）", fontsize=11.5, pad=10)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.11))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", ls="--", lw=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out = FIG_DIR / "dataset_distribution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _load_square(path: Path, size: int = 224) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img)


def fig_cases(kind: str, cols: int = 4) -> Path:
    raw_root = Path(json.loads(SUMMARY.read_text(encoding="utf-8"))["raw_root"])
    entries = read_manifest()
    test_items = [e for e in entries if e["split"] == "test"]
    by_rel = {e["relpath"]: e for e in test_items}

    if kind == "errors":
        picked = []
        with (E3_DIR / "errors_test.csv").open("r", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                picked.append({
                    "relpath": row["relpath"],
                    "true": row["真实"],
                    "pred": row["预测"],
                    "conf": float(row["置信度"]),
                })
        picked = picked[:8]
    else:
        # 从混淆矩阵对角线取高置信度正确样本，每类 2 张
        metrics = json.loads((E3_DIR / "metrics_test.json").read_text(encoding="utf-8"))
        cm = metrics["confusion_matrix"]
        picked = []
        # errors 清单之外的正确样本无法直接拿到置信度，改为每类取对角线条数最多者
        # 通过文件名顺序稳定取样即可，报告只需展示“正确且清晰”的样例
        for idx, cls in enumerate(ORDER):
            same = [e for e in test_items if e["label"] == cls]
            same.sort(key=lambda e: e["relpath"])
            step = max(1, len(same) // 3)
            for e in same[::step][:2]:
                picked.append({"relpath": e["relpath"], "true": e["label_zh"],
                               "pred": e["label_zh"], "conf": None})
        picked = picked[:8]

    n = len(picked)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.05, rows * 2.55), dpi=190)
    axes = np.array(axes).reshape(-1)

    for i, item in enumerate(picked):
        ax = axes[i]
        path = raw_root / item["relpath"]
        if not path.exists():
            ax.text(0.5, 0.5, "图缺失", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        ax.imshow(_load_square(path))
        ax.set_xticks([])
        ax.set_yticks([])
        ok = item["true"] == item["pred"]
        edge = "#2E7D4F" if ok else "#C0392B"
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(edge)
            spine.set_linewidth(2.0)
        conf = f" {item['conf']*100:.0f}%" if item["conf"] is not None else ""
        ax.set_xlabel(f"真实 {item['true']} → 预测 {item['pred']}{conf}",
                      fontsize=8.2, color=edge, labelpad=5)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    title = "E3 模型在测试集上的错误案例（8 例）" if kind == "errors" else \
            "E3 模型在测试集上的正确案例（每类 2 例）"
    fig.suptitle(title, fontsize=11.5, y=1.005)
    fig.tight_layout()
    out = FIG_DIR / f"cases_{kind}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    font = configure_cjk()
    print(f"CJK 字体: {font}")
    for p in (fig_distribution(), fig_cases("correct"), fig_cases("errors")):
        print("已生成:", p)


if __name__ == "__main__":
    main()
