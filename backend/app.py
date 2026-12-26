"""Local FastAPI service for the scratch CNN face embedding model.

The recognition model is never downloaded by this service. Copy the trained
checkpoint and config.json from Colab into models/ before using inference.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

try:
    from .model import FaceEmbeddingNet
except ImportError:  # supports: uvicorn app:app from backend/
    from model import FaceEmbeddingNet

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("FACE_MODEL_PATH", ROOT / "models" / "best_face_model.pth"))
CONFIG_PATH = Path(os.getenv("FACE_CONFIG_PATH", ROOT / "models" / "config.json"))
GALLERY_PATH = Path(os.getenv("FACE_GALLERY_PATH", ROOT / "models" / "gallery.json"))
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_VIDEO_FRAMES = 300
FRAME_STRIDE = max(1, int(os.getenv("VIDEO_FRAME_STRIDE", "3")))

app = FastAPI(title="LFW Scratch CNN Face Recognition", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model: FaceEmbeddingNet | None = None
model_error: str | None = None
train_mean, train_std = 0.5, 0.25
input_height, input_width = 62, 47
recognition_threshold = 0.5
gallery: dict[str, list[list[float]]] = {}
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _load_artifacts() -> None:
    """Load model/config if present. API stays available to report setup errors."""
    global model, model_error, train_mean, train_std
    global input_height, input_width, recognition_threshold, gallery
    if not MODEL_PATH.is_file():
        model_error = f"Model checkpoint not found: {MODEL_PATH}"
        return
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
        cfg = checkpoint.get("config", {})
        if CONFIG_PATH.is_file():
            with CONFIG_PATH.open(encoding="utf-8") as handle:
                cfg.update(json.load(handle))
        class_ids = checkpoint.get("train_class_ids", [])
        shape = checkpoint.get("input_shape", cfg.get("input_shape", [62, 47]))
        input_height, input_width = int(shape[0]), int(shape[1])
        train_mean = float(checkpoint.get("train_mean", cfg.get("train_mean", 0.5)))
        train_std = float(checkpoint.get("train_std", cfg.get("train_std", 0.25)))
        recognition_threshold = float(cfg.get("selected_threshold", 0.5))
        model = FaceEmbeddingNet(int(cfg.get("embedding_dim", 128)), len(class_ids)).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        model_error = None
        if GALLERY_PATH.is_file():
            with GALLERY_PATH.open(encoding="utf-8") as handle:
                gallery = json.load(handle)
    except Exception as exc:
        model = None
        model_error = f"Could not load model/config: {type(exc).__name__}: {exc}"


@app.on_event("startup")
def startup() -> None:
    _load_artifacts()


def _require_model() -> FaceEmbeddingNet:
    if model is None:
        raise HTTPException(status_code=503, detail=model_error or "Model is not loaded.")
    if face_detector.empty():
        raise HTTPException(status_code=500, detail="OpenCV Haar face detector failed to load.")
    return model


async def _read_upload(file: UploadFile, limit: int) -> bytes:
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"Upload exceeds {limit // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return data


def _decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=415, detail="File is not a readable image.")
    return image


def _find_faces(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    return [tuple(map(int, box)) for box in boxes]


def _embed_crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    net = _require_model()
    x, y, w, h = box
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crop = gray[max(0, y):y+h, max(0, x):x+w]
    if crop.size == 0:
        raise HTTPException(status_code=422, detail="Detected face crop is empty.")
    crop = cv2.resize(crop, (input_width, input_height), interpolation=cv2.INTER_AREA)
    arr = crop.astype(np.float32) / 255.0
    arr = (arr - train_mean) / max(train_std, 1e-6)
    tensor = torch.from_numpy(arr)[None, None].to(device)
    with torch.inference_mode():
        embedding = net(tensor)[0].detach().cpu().numpy()
    return embedding.astype(float)


def _gallery_centroids() -> dict[str, np.ndarray]:
    result = {}
    for name, vectors in gallery.items():
        if vectors:
            centroid = np.asarray(vectors, dtype=np.float32).mean(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
            result[name] = centroid
    return result


def _match(embedding: np.ndarray) -> dict[str, Any]:
    centroids = _gallery_centroids()
    if not centroids:
        return {"name": "Unknown", "score": None, "matched": False}
    names = list(centroids)
    scores = np.asarray([np.dot(embedding, centroids[n]) for n in names])
    index = int(scores.argmax())
    score = float(scores[index])
    matched = score >= recognition_threshold
    return {"name": names[index] if matched else "Unknown",
            "candidate": names[index], "score": score, "matched": matched}


def _persist_gallery() -> None:
    GALLERY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = GALLERY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(gallery, indent=2), encoding="utf-8")
    tmp.replace(GALLERY_PATH)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok" if model is not None else "model_unavailable",
        "device": str(device),
        "model_path": str(MODEL_PATH),
        "model_error": model_error,
        "gallery_people": len(gallery),
        "threshold": recognition_threshold,
    }


@app.get("/gallery")
def list_gallery() -> dict[str, Any]:
    _require_model()
    return {"people": sorted(gallery), "count": len(gallery)}


@app.post("/enroll")
async def enroll(name: str = Form(...), file: UploadFile = File(...)) -> dict[str, Any]:
    _require_model()
    name = name.strip()
    if not name or len(name) > 80 or not re.fullmatch(r"[\w .'-]+", name, flags=re.UNICODE):
        raise HTTPException(status_code=422, detail="Name must be 1-80 letters, numbers, spaces, or ._'-.")
    image = _decode_image(await _read_upload(file, MAX_IMAGE_BYTES))
    boxes = _find_faces(image)
    if not boxes:
        raise HTTPException(status_code=422, detail="No face detected; try a clear, front-facing image.")
    box = max(boxes, key=lambda item: item[2] * item[3])
    embedding = _embed_crop(image, box).tolist()
    gallery.setdefault(name, []).append(embedding)
    _persist_gallery()
    return {"enrolled": name, "images_for_person": len(gallery[name]), "face_box": box}


@app.post("/recognize")
async def recognize(file: UploadFile = File(...)) -> dict[str, Any]:
    started = time.perf_counter()
    _require_model()
    image = _decode_image(await _read_upload(file, MAX_IMAGE_BYTES))
    boxes = _find_faces(image)
    results = []
    for box in boxes:
        results.append({"box": box, **_match(_embed_crop(image, box))})
    return {"faces_found": len(boxes),
            "message": None if boxes else "No face detected in this image.",
            "threshold": recognition_threshold,
            "processing_ms": round((time.perf_counter() - started) * 1000, 2),
            "results": results}


@app.post("/recognize/video")
async def recognize_video(file: UploadFile = File(...)) -> dict[str, Any]:
    started = time.perf_counter()
    _require_model()
    data = await _read_upload(file, MAX_VIDEO_BYTES)
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(data)
            temp_path = handle.name
        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=415, detail="Could not open this video.")
        results, frame_index = [], 0
        while len(results) < MAX_VIDEO_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % FRAME_STRIDE == 0:
                faces = []
                for box in _find_faces(frame):
                    faces.append({"box": box, **_match(_embed_crop(frame, box))})
                results.append({"frame": frame_index, "faces": faces})
            frame_index += 1
        cap.release()
        elapsed = max(time.perf_counter() - started, 1e-9)
        return {"sampled_frames": len(results), "decoded_frames": frame_index,
                "frame_stride": FRAME_STRIDE, "processing_seconds": round(elapsed, 3),
                "sampled_fps": round(len(results) / elapsed, 2), "results": results}
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
