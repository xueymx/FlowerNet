# -*- coding: utf-8 -*-
"""生成系统架构图：离线训练链与在线推理链。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "figures" / "architecture.png"

CJK = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC")
for name in CJK:
    if name in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, title, body, face, edge):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.3, edgecolor=edge, facecolor=face, zorder=2))
    ax.text(x, y + 0.17, title, ha="center", va="center", fontsize=9.2,
            color="#102A56", fontweight="bold", zorder=3)
    ax.text(x, y - 0.13, body, ha="center", va="center", fontsize=7.6,
            color="#41506B", linespacing=1.5, zorder=3)


def arrow(ax, x1, x2, y):
    ax.add_patch(FancyArrowPatch(
        (x1, y), (x2, y), arrowstyle="-|>", mutation_scale=13,
        linewidth=1.2, color="#7E93A8", zorder=1))


def main() -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.0), dpi=200)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    xs = [1.0, 3.0, 5.0, 7.0, 9.0]
    w, h = 1.70, 0.92
    off_face, off_edge = "#EEF3F9", "#8FA6BE"
    on_face, on_edge = "#E8F1FB", "#1565C0"

    ax.text(0.05, 3.82, "离线训练", fontsize=10, color="#1F4E79", fontweight="bold")
    ax.plot([0.05, 9.95], [3.70, 3.70], color="#D6DEE8", linewidth=0.8, zorder=0)

    off = [("真实图片", "flower_photos\n3670 张"),
           ("数据清洗", "pHash 去重\n3652 张"),
           ("分层划分", "2556 / 548 / 548\nseed=42"),
           ("训练", "train.py\nE1 / E2 / E3"),
           ("权重与日志", "best_model.pth\nruns/ 6 类标量")]
    y_off = 3.15
    for i, (t, b) in enumerate(off):
        box(ax, xs[i], y_off, w, h, t, b, off_face, off_edge)
        if i:
            arrow(ax, xs[i - 1] + w / 2 + 0.02, xs[i] - w / 2 - 0.02, y_off)

    ax.text(0.05, 2.02, "在线推理", fontsize=10, color="#1565C0", fontweight="bold")
    ax.plot([0.05, 9.95], [1.90, 1.90], color="#D6DEE8", linewidth=0.8, zorder=0)

    on = [("用户浏览器", "上传图片 / 摄像头\n原生 HTML+JS"),
          ("FastAPI 服务", "/predict\n启动时加载权重"),
          ("预处理", "Resize 256\nCenterCrop 224"),
          ("ResNet18", "11.18 M 参数\nCPU 单图约 53 ms"),
          ("结果返回", "类别 / Top-3\n置信度 / 耗时")]
    y_on = 1.35
    for i, (t, b) in enumerate(on):
        box(ax, xs[i], y_on, w, h, t, b, on_face, on_edge)
        if i:
            arrow(ax, xs[i - 1] + w / 2 + 0.02, xs[i] - w / 2 - 0.02, y_on)

    # 权重从离线链注入在线链
    ax.add_patch(FancyArrowPatch(
        (xs[4], y_off - h / 2 - 0.02), (xs[3], y_on + h / 2 + 0.02),
        arrowstyle="-|>", mutation_scale=13, linewidth=1.2,
        color="#00897B", linestyle=(0, (5, 3)), zorder=1,
        connectionstyle="arc3,rad=-0.25"))
    ax.text(8.62, 2.30, "加载权重", fontsize=7.4, color="#00695C", ha="center")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("已生成:", OUT)


if __name__ == "__main__":
    main()
