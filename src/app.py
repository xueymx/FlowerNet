"""FastAPI inference service for the flower classifier.

The service loads one checkpoint at startup, validates its metadata contract,
and serves both uploaded-image and camera-frame inference through /predict.
"""

from __future__ import annotations

import io
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES, CLASSES_ZH, build_transforms  # noqa: E402
from model import load_model, sha256_file, validate_meta_compatibility  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
MODEL_PATH = Path(os.environ.get("FLOWER_MODEL", ROOT_DIR / "models" / "best_model.pth"))
MODEL_SHA256 = os.environ.get("FLOWER_MODEL_SHA256", "").strip().lower()
CONFIG_PATH = Path(os.environ.get("FLOWER_CONFIG", ROOT_DIR / "models" / "model_config.json"))

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
LOW_CONFIDENCE = 0.60

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("flower")

state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"模型文件不存在：{MODEL_PATH}\n"
            "请先训练：python src/train.py --arch resnet18 --epochs 12\n"
            "或用环境变量 FLOWER_MODEL 指定其它权重路径。"
        )

    if MODEL_SHA256:
        actual_sha256 = sha256_file(MODEL_PATH)
        if actual_sha256 != MODEL_SHA256:
            raise RuntimeError(
                f"模型 SHA-256 校验失败：期望 {MODEL_SHA256}，实际 {actual_sha256}"
            )

    logger.info("加载模型 %s", MODEL_PATH)
    model, checkpoint_meta = load_model(MODEL_PATH, device=device)
    meta = checkpoint_meta

    if CONFIG_PATH.exists():
        file_meta = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        validate_meta_compatibility(checkpoint_meta, file_meta)
        # Only display/statistics fields may be refreshed; semantic fields must match.
        meta = {
            **checkpoint_meta,
            **{key: value for key, value in file_meta.items() if value is not None},
        }

    image_size = int(meta.get("image_size", 224))
    state.update(
        {
            "model": model,
            "meta": meta,
            "device": device,
            "transform": build_transforms(train=False, image_size=image_size),
            "classes": meta.get("classes", list(CLASSES)),
            "classes_zh": meta.get("classes_zh", CLASSES_ZH),
            "image_size": image_size,
            "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    logger.info(
        "模型就绪 | arch=%s | 输入=%d | 类别=%d | 设备=%s",
        meta.get("arch", "unknown"), image_size, len(state["classes"]), device,
    )
    yield
    state.clear()
    logger.info("服务已停止，模型已释放")


app = FastAPI(
    title="花卉图像识别与 Web 推理系统",
    description="基于 PyTorch ResNet18 的五类花卉识别服务",
    version="1.0.0",
    lifespan=lifespan,
)

# Loopback origins and file:// pages (Origin: null) are supported without wildcard CORS.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^(http://(?:localhost|127\.0\.0\.1)(?::\d+)?|null)$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _infer(image_bytes: bytes) -> dict[str, Any]:
    model = state["model"]
    transform = state["transform"]
    classes = state["classes"]
    classes_zh = state["classes_zh"]
    device = state["device"]

    with Image.open(io.BytesIO(image_bytes)) as raw:
        raw.verify()
    with Image.open(io.BytesIO(image_bytes)) as raw:
        width, height = raw.size
        if width * height > MAX_IMAGE_PIXELS:
            raise ValueError("图片像素尺寸过大")
        image = ImageOps.exif_transpose(raw).convert("RGB")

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
    top_prob, top_idx = probs.topk(min(3, len(classes)))
    top3 = [
        {
            "class": classes[index],
            "label_zh": classes_zh.get(classes[index], classes[index]),
            "score": round(float(score), 6),
        }
        for score, index in zip(top_prob.tolist(), top_idx.tolist())
    ]
    best = top3[0]
    meta = state["meta"]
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
        "image_size": state["image_size"],
    }


@app.get("/health", summary="健康检查")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if "model" in state else "loading",
        "model_loaded": "model" in state,
        "device": state.get("device"),
        "loaded_at": state.get("loaded_at"),
    }


@app.get("/model-info", summary="模型信息")
async def model_info() -> dict[str, Any]:
    if "model" not in state:
        raise HTTPException(status_code=503, detail="模型未就绪")
    meta = state["meta"]
    params = meta.get("params")
    try:
        if params is None:
            params = sum(p.numel() for p in state["model"].parameters())
    except Exception:  # noqa: BLE001
        params = None
    return {
        "model_name": meta.get("model_name", "ResNet18"),
        "model_version": meta.get("model_version", "unknown"),
        "arch": meta.get("arch", "resnet18"),
        "classes": state["classes"],
        "classes_zh": state["classes_zh"],
        "num_classes": len(state["classes"]),
        "image_size": state["image_size"],
        "device": state["device"],
        "params": params,
        "metrics": meta.get("metrics", {}),
        "trained_at": meta.get("trained_at"),
        "best_epoch": meta.get("best_epoch"),
        "mock": False,
    }


@app.post("/predict", summary="图片推理")
async def predict(request: Request, file: UploadFile = File(...)) -> JSONResponse:
    if "model" not in state:
        raise HTTPException(status_code=503, detail="模型未就绪，请稍后重试")
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型 {suffix or '（无扩展名）'}，请上传 JPG、PNG 或 WEBP",
        )

    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_BYTES + 64 * 1024:
                raise HTTPException(status_code=413, detail="图片超过 10 MB，请压缩后重试")
        except ValueError:
            raise HTTPException(status_code=400, detail="无效的 Content-Length") from None

    payload = bytearray()
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        payload.extend(chunk)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="图片超过 10 MB，请压缩后重试")
    if not payload:
        raise HTTPException(status_code=400, detail="文件为空，请重新选择")
    payload_bytes = bytes(payload)

    started = time.perf_counter()
    try:
        result = await run_in_threadpool(_infer, payload_bytes)
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="文件不是有效图片") from None
    except Exception as exc:  # noqa: BLE001
        logger.exception("推理失败")
        raise HTTPException(
            status_code=500,
            detail=f"预测失败，请重试（{type(exc).__name__}）",
        ) from None

    total_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "%s -> %s %.3f | 推理 %.1f ms | 往返 %.1f ms | %d KB",
        "upload", result["label_zh"], result["confidence"],
        result["latency_ms"], total_ms, len(payload_bytes) // 1024,
    )
    return JSONResponse(content=result)


@app.get("/api/info", include_in_schema=False)
async def api_info() -> dict[str, Any]:
    return {"service": "flower-classifier", "ready": "model" in state, "version": "1.0.0"}


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
    logger.info("已挂载前端静态目录 %s", FRONTEND_DIR)
else:
    logger.warning("未找到前端目录 %s，仅提供接口", FRONTEND_DIR)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("FLOWER_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLOWER_PORT", "8000")),
        log_level="info",
    )
