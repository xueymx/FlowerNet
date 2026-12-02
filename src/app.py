"""FastAPI 服务入口：加载 best_model.pth，提供推理接口，并托管前端页面。

设计要点：
1. 模型在启动时加载一次并常驻内存。加载失败直接拒绝启动——不允许服务在
   「模型缺失」状态下对外提供接口，否则前端会拿到看似正常但毫无意义的预测。
2. 推理放在线程池里跑。PyTorch 前向是同步阻塞的，直接写在 async 函数里
   会卡住事件循环，实时识别模式连续发帧时会明显掉帧。
3. 实时识别与图片识别共用 /predict，前端抓帧后同样以 multipart 提交，
   服务端不区分来源，也就不存在两套推理逻辑漂移的问题。

启动：
    python src/app.py
    uvicorn app:app --app-dir src --host 127.0.0.1 --port 8000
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
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CLASSES, CLASSES_ZH, build_transforms  # noqa: E402
from model import load_model  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
MODEL_PATH = Path(os.environ.get("FLOWER_MODEL", ROOT_DIR / "models" / "best_model.pth"))
CONFIG_PATH = Path(os.environ.get("FLOWER_CONFIG", ROOT_DIR / "models" / "model_config.json"))

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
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

    logger.info("加载模型 %s", MODEL_PATH)
    model, meta = load_model(MODEL_PATH, device=device)

    if CONFIG_PATH.exists():
        try:
            file_meta = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            # 配置文件优先：它可能比 checkpoint 内的 meta 更新（例如补了指标）
            meta = {**meta, **{k: v for k, v in file_meta.items() if v is not None}}
        except json.JSONDecodeError:
            logger.warning("model_config.json 解析失败，改用 checkpoint 内的元信息")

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

# 前端可能以 file:// 直接打开（Origin 为 null），开发期放开跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _infer(image_bytes: bytes) -> dict[str, Any]:
    """同步推理，由 run_in_threadpool 调用。"""
    model = state["model"]
    transform = state["transform"]
    classes = state["classes"]
    classes_zh = state["classes_zh"]
    device = state["device"]

    with Image.open(io.BytesIO(image_bytes)) as raw:
        raw.verify()  # 先验一次，快速识别扩展名伪装的非图片文件
    with Image.open(io.BytesIO(image_bytes)) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")

    tensor = transform(image).unsqueeze(0).to(device)
    started = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    latency_ms = (time.perf_counter() - started) * 1000

    top_prob, top_idx = probs.topk(min(3, len(classes)))
    top3 = [
        {
            "class": classes[i],
            "label_zh": classes_zh.get(classes[i], classes[i]),
            "score": round(float(p), 6),
        }
        for p, i in zip(top_prob.tolist(), top_idx.tolist())
    ]
    best = top3[0]
    meta = state["meta"]
    return {
        "prediction": best["class"],
        "label_zh": best["label_zh"],
        "confidence": best["score"],
        "top3": top3,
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
async def predict(file: UploadFile = File(...)) -> JSONResponse:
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

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="文件为空，请重新选择")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="图片超过 10 MB，请压缩后重试")

    started = time.perf_counter()
    try:
        result = await run_in_threadpool(_infer, payload)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="文件不是有效图片") from None
    except Exception as exc:  # noqa: BLE001 - 兜底，避免裸异常变成 500 白页
        logger.exception("推理失败")
        raise HTTPException(status_code=500, detail=f"预测失败，请重试（{type(exc).__name__}）") from None

    total_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "%s -> %s %.3f | 推理 %.1f ms | 往返 %.1f ms | %d KB",
        file.filename, result["label_zh"], result["confidence"],
        result["latency_ms"], total_ms, len(payload) // 1024,
    )
    return JSONResponse(content=result)


@app.get("/api/info", include_in_schema=False)
async def api_info() -> dict[str, Any]:
    """给前端做连通性自检用的轻量接口。"""
    return {"service": "flower-classifier", "ready": "model" in state, "version": "1.0.0"}


if FRONTEND_DIR.is_dir():
    # 必须放在所有 API 路由之后挂载，否则 "/" 会吞掉全部请求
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
