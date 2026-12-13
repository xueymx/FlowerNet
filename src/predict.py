"""单张图片推理，命令行版。

前端页面的推理走 app.py；本脚本用于快速验证一张图、
以及在答辩现场演示「同一个模型、同一套预处理」时对照结果。

用法：
    python src/predict.py dataset/samples/sample_05_daisy.jpg
    python src/predict.py 某张图.jpg --topk 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES, CLASSES_ZH, build_transforms  # noqa: E402
from model import load_model  # noqa: E402

LOW_CONFIDENCE = 0.60


def predict_image(
    model: torch.nn.Module,
    meta: dict,
    image_path: str | Path,
    device: str = "cpu",
    topk: int = 3,
) -> dict:
    """Return the same semantic result contract as POST /predict."""
    image_size = int(meta.get("image_size", 224))
    classes = meta.get("classes", list(CLASSES))
    classes_zh = meta.get("classes_zh", CLASSES_ZH)

    transform = build_transforms(train=False, image_size=image_size)
    with Image.open(image_path) as img:
        image = ImageOps.exif_transpose(img).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)

    started = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    latency_ms = (time.perf_counter() - started) * 1000

    probabilities = [
        {
            "class": name,
            "label_zh": classes_zh.get(name, name),
            "score": round(float(score), 6),
        }
        for name, score in zip(classes, probs.tolist())
    ]
    top_prob, top_idx = probs.topk(min(topk, len(classes)))
    top3 = [
        {
            "class": classes[index],
            "label_zh": classes_zh.get(classes[index], classes[index]),
            "score": round(float(score), 6),
        }
        for score, index in zip(top_prob.tolist(), top_idx.tolist())
    ]
    best = top3[0]
    return {
        "prediction": best["class"],
        "label_zh": best["label_zh"],
        "confidence": best["score"],
        "top3": top3,
        "probabilities": probabilities,
        "low_confidence": best["score"] < LOW_CONFIDENCE,
        "latency_ms": round(latency_ms, 2),
        "model_version": meta.get("model_version", "unknown"),
        "model_name": meta.get("model_name", "ResNet18"),
        "image_size": image_size,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="单张图片推理")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/best_model.pth"))
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    if not args.image.exists():
        print(f"[error] 图片不存在：{args.image}")
        return 2

    try:
        model, meta = load_model(args.model, device=args.device)
    except FileNotFoundError:
        print(f"[error] 找不到模型权重 {args.model}，请先训练或用 --model 指定")
        return 2
    result = predict_image(model, meta, args.image, device=args.device, topk=args.topk)

    print(f"图片      : {args.image}")
    print(f"预测结果  : {result['label_zh']} ({result['prediction']})  置信度 {result['confidence']:.2%}")
    print(f"推理耗时  : {result['latency_ms']:.1f} ms")
    print(f"模型版本  : {result['model_version']}")
    print("Top-3     :")
    for rank, item in enumerate(result["top3"], start=1):
        bar = "█" * max(1, int(item["score"] * 40))
        print(f"  {rank}. {item['label_zh']:<4}({item['class']:<10}) {item['score']:.4f} {bar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
