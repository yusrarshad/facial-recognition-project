"""Local FastAPI service for the scratch CNN face embedding model.

The recognition model is never downloaded by this service. Copy the trained
checkpoint and optional config.json from Colab into models/ before using inference.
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
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

try:
    from .model import FaceEmbeddingNet
except ImportError:  # supports: uvicorn app:app from backend/
    from model import FaceEmbeddingNet

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("FACE_MODEL_PATH", ROOT / "models" / "best_face_model.pth"))
CONFIG_PATH = Path(os.getenv("FACE_CONFIG_PATH", ROOT / "models" / "config.json"))
GALLERY_PATH = Path(os.getenv("FACE_GALLERY_PATH", ROOT / "models" / "gallery_v2.json"))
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
        # Calibrate this floor from the current 4-photo gallery: leave-one-out
        # mean cosine across the other three genuine references ranged from
        # 0.605 to 0.735. This remains provisional until impostor clips are tested.
        configured_threshold = float(cfg.get("identification_threshold", 0.5))
        requested_threshold = float(os.getenv("FACE_MATCH_THRESHOLD", "0.60"))
        recognition_threshold = max(configured_threshold, requested_threshold)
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
    # Preserve face proportions when converting a square detection to 62 x 47.
    height = round(w * input_height / input_width)
    top = y + (h - height) // 2
    bottom = top + height
    crop = gray[max(0, top):bottom, x:x+w]
    crop = cv2.copyMakeBorder(crop, max(0, -top), max(0, bottom-gray.shape[0]),
                              0, 0, cv2.BORDER_REPLICATE)
    crop = cv2.resize(crop, (input_width, input_height), interpolation=cv2.INTER_AREA)
    # Average the original and mirrored views for webcam orientation changes.
    views = np.stack([crop, np.fliplr(crop)]).astype(np.float32) / 255.0
    views = (views - train_mean) / max(train_std, 1e-6)
    with torch.inference_mode():
        features = net(torch.from_numpy(views)[:, None].to(device))
        return F.normalize(features.mean(0), dim=0).cpu().numpy().astype(float)


def _match(embedding: np.ndarray) -> dict[str, Any]:
    # Score against every enrolled photo so two accidental near-matches cannot
    # outweigh disagreement with the rest of a person's references.
    scores = []
    for name, vectors in gallery.items():
        if vectors:
            similarities = np.asarray(vectors) @ embedding
            score = float(similarities.mean())
            support_cutoff = 0.55
            support = int(np.count_nonzero(similarities >= support_cutoff))
            required_support = max(1, int(np.ceil(len(similarities) * 0.75)))
            scores.append((score, name, support, required_support, len(similarities)))
    if not scores:
        return {"name": "Unknown", "score": None, "matched": False, "reason": "Empty gallery"}
    scores.sort(reverse=True)
    score, name, support, required_support, reference_count = scores[0]
    runner_score, runner_name = (scores[1][0], scores[1][1]) if len(scores) > 1 else (None, None)
    margin = score - runner_score if runner_score is not None else None
    reason = None
    if score < recognition_threshold:
        reason = "Below similarity threshold"
    elif support < required_support:
        reason = "Enrolled photos do not agree"
    elif margin is not None and margin < 0.05:
        reason = "Two identities scored too closely"
    return {"name": name if reason is None else "Unknown", "score": score,
            "matched": reason is None, "reason": reason,
            "candidate": name, "runner_up": runner_name, "margin": margin,
            "reference_support": support, "reference_count": reference_count}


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


class MergeRequest(BaseModel):
    keep_name: str
    merge_name: str


@app.post("/gallery/merge")
def merge_gallery_identities(request: MergeRequest) -> dict[str, Any]:
    """Combine two confirmed duplicate labels while preserving their embeddings."""
    _require_model()
    keep = next((n for n in gallery if n.casefold() == request.keep_name.strip().casefold()), None)
    merge = next((n for n in gallery if n.casefold() == request.merge_name.strip().casefold()), None)
    if keep is None or merge is None:
        raise HTTPException(status_code=404, detail="One of the selected gallery names no longer exists.")
    if keep == merge:
        raise HTTPException(status_code=422, detail="Choose two different gallery names.")
    merged_vectors = gallery[keep] + gallery[merge]
    if not merged_vectors:
        raise HTTPException(status_code=422, detail="The selected gallery entries contain no embeddings.")
    # Back up the local private gallery before changing it. This file stays ignored by Git.
    if GALLERY_PATH.exists():
        backup = GALLERY_PATH.with_name(f"{GALLERY_PATH.stem}.before-merge-{int(time.time())}.json")
        backup.write_bytes(GALLERY_PATH.read_bytes())
    gallery[keep] = merged_vectors
    del gallery[merge]
    _persist_gallery()
    return {"kept": keep, "merged": merge, "images_for_person": len(merged_vectors),
            "people_remaining": len(gallery)}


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
    if len(boxes) != 1:
        raise HTTPException(422, "Multiple faces detected. Use a solo photo.")
    box = boxes[0]
    if box[2] < 60:
        raise HTTPException(422, "Face too small. Move closer to the camera.")
    if name.casefold() == "unknown":
        raise HTTPException(422, "Please choose another name.")
    name = next((key for key in gallery if key.casefold() == name.casefold()), name)
    embedding = _embed_crop(image, box)
    if gallery.get(name):
        similarities = np.asarray(gallery[name]) @ embedding
        if similarities.max() > 0.99999:
            raise HTTPException(422, "Already enrolled. Try a different photo.")
        if similarities.max() < 0.35:
            raise HTTPException(422, "Inconsistent sample. Check the name and retry in good light.")
    gallery.setdefault(name, []).append(embedding.tolist())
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

