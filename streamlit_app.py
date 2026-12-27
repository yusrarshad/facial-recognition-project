"""Streamlit UI for FastAPI enrollment, image/video recognition, and live webcam boxes."""
from __future__ import annotations

import io
import os
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageDraw

try:
    import av
    from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
    WEBRTC_IMPORT_ERROR = None
except ImportError as exc:
    av = None
    VideoProcessorBase = object
    webrtc_streamer = None
    WEBRTC_IMPORT_ERROR = str(exc)

st.set_page_config(page_title="LFW Face Recognition", page_icon="👤", layout="wide")
st.title("LFW Scratch CNN Face Recognition")
st.caption("Local classroom demo · PyTorch model trained from scratch · FastAPI backend")

with st.sidebar:
    st.header("Local API")
    api_base = st.text_input("FastAPI URL", value="http://127.0.0.1:8000").strip().rstrip("/")
    try:
        health_response = requests.get(f"{api_base}/health", timeout=4)
        health_response.raise_for_status()
        health = health_response.json()
        if health.get("status") == "ok":
            st.success(f"Ready · {health.get('device')} · {health.get('gallery_people', 0)} enrolled")
            st.caption(f"Validation threshold: {health.get('threshold')}")
            if health.get("gallery_people", 0) == 0:
                st.warning("Gallery is empty. Use Enroll Me once before expecting your name.")
        else:
            st.error(health.get("model_error") or "Model is not loaded. Check the models folder.")
    except requests.RequestException as exc:
        health = {}
        st.error("Cannot reach FastAPI. Start the backend on port 8000.")
        st.caption(str(exc))
    st.divider()
    st.caption("Face photos and gallery embeddings are sent/stored locally. Do not commit them.")

def post_upload(path: str, uploaded: Any, extra: dict[str, str] | None = None) -> dict[str, Any]:
    if uploaded is None:
        raise ValueError("Choose or capture a file first.")
    files = {"file": (getattr(uploaded, "name", "capture.jpg"),
                      uploaded.getvalue(), getattr(uploaded, "type", None) or "application/octet-stream")}
    try:
        response = requests.post(f"{api_base}{path}", files=files, data=extra or {}, timeout=180)
        payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not contact FastAPI: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError("FastAPI returned an unreadable response.") from exc
    if not response.ok:
        raise RuntimeError(payload.get("detail", f"Request failed ({response.status_code})"))
    return payload

def draw_boxes(image: Image.Image, results: list[dict[str, Any]]) -> Image.Image:
    image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    width = max(3, image.width // 250)
    for item in results:
        x, y, w, h = map(int, item["box"])
        color = "#16a085" if item.get("matched") else "#e05b45"
        draw.rectangle((x, y, x + w, y + h), outline=color, width=width)
        score = item.get("score")
        label = item.get("name", "Unknown")
        if score is not None:
            label += f" · {score:.3f}"
        draw.rectangle((x, max(0, y - 24), x + max(80, len(label) * 8), y), fill=color)
        draw.text((x + 4, max(1, y - 21)), label, fill="white")
    return image

def show_annotated(image_bytes: bytes, results: list[dict[str, Any]], caption: str) -> None:
    image = Image.open(io.BytesIO(image_bytes))
    st.image(draw_boxes(image, results), caption=caption, use_container_width=True)

def show_video_frames(video_bytes: bytes, detections: list[dict[str, Any]], limit: int = 8) -> None:
    """Draw backend face boxes on sampled video frames for visible review."""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".video") as handle:
            handle.write(video_bytes)
            temp_path = handle.name
        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            st.warning("Video was analyzed, but its sampled frames could not be previewed.")
            return
        selected = detections[:limit]
        cols = st.columns(min(4, max(1, len(selected))))
        for i, item in enumerate(selected):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(item["frame"]))
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            annotated = draw_boxes(pil_image, item.get("faces", []))
            with cols[i % len(cols)]:
                st.image(annotated, caption=f"Frame {item['frame']}", use_container_width=True)
        cap.release()
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)

class LiveRecognitionProcessor(VideoProcessorBase):
    """Calls the local API at a modest interval and draws the latest result per frame."""
    def __init__(self, base_url: str):
        self.base_url = base_url
        self.last_request = 0.0
        self.last_results: list[dict[str, Any]] = []
        self.message = "Waiting for face detection…"
        self.busy = False

    def recv(self, frame: Any) -> Any:
        image = frame.to_ndarray(format="bgr24")
        now = time.monotonic()
        if not self.busy and now - self.last_request >= 0.8:
            self.busy = True
            self.last_request = now
            try:
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
                if ok:
                    response = requests.post(
                        f"{self.base_url}/recognize",
                        files={"file": ("live.jpg", encoded.tobytes(), "image/jpeg")},
                        timeout=5,
                    )
                    payload = response.json()
                    if response.ok:
                        self.last_results = payload.get("results", [])
                        self.message = payload.get("message") or ""
                    else:
                        self.message = str(payload.get("detail", "API request failed"))
            except Exception as exc:
                self.message = f"API error: {exc}"
            finally:
                self.busy = False

        for item in self.last_results:
            x, y, w, h = map(int, item["box"])
            color = (50, 205, 160) if item.get("matched") else (70, 100, 245)
            cv2.rectangle(image, (x, y), (x + w, y + h), color, max(2, image.shape[1] // 350))
            label = item.get("name", "Unknown")
            if item.get("score") is not None:
                label += f" {item['score']:.2f}"
            font_scale = max(0.5, image.shape[1] / 1300)
            cv2.putText(image, label, (x, max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, color, max(1, image.shape[1] // 500), cv2.LINE_AA)
        if not self.last_results and self.message:
            cv2.putText(image, self.message[:70], (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (20, 40, 220), 2, cv2.LINE_AA)
        return av.VideoFrame.from_ndarray(image, format="bgr24")

gallery_tab, enroll_tab, image_tab, video_tab, camera_tab = st.tabs(
    ["Gallery", "Enroll Me", "Image", "Video", "Live webcam"]
)

with gallery_tab:
    st.subheader("Enrolled people")
    try:
        response = requests.get(f"{api_base}/gallery", timeout=8)
        if response.ok:
            people = response.json().get("people", [])
            if people:
                st.success(f"{len(people)} enrolled: " + ", ".join(people))
            else:
                st.info("No one enrolled yet. Open Enroll Me and capture a reference photo.")
        else:
            st.warning(response.json().get("detail", "Gallery unavailable; check model setup."))
    except requests.RequestException as exc:
        st.error(f"Could not load gallery: {exc}")

with enroll_tab:
    st.subheader("One-time setup: enroll yourself")
    st.write("Enter your name, allow the camera, capture a clear front-facing photo, then press Enroll Me.")
    person_name = st.text_input("Name shown on the box", value="Me", max_chars=80, key="enroll_name")
    self_photo = st.camera_input("Capture your enrollment photo", key="self_enrollment_photo")
    more_photos = st.file_uploader(
        "Optional: add more photos of the same person for steadier matching",
        type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="extra_enroll_photos",
    )
    if st.button("Enroll Me", type="primary", disabled=not person_name or not self_photo):
        sources = [self_photo] + (more_photos or [])
        completed = 0
        for photo in sources:
            try:
                result = post_upload("/enroll", photo, {"name": person_name.strip()})
                completed += 1
                st.write(f"Added photo {completed}; {result.get('images_for_person')} reference(s) saved for {person_name}.")
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))
        if completed:
            st.success(f"Setup complete. Gallery has {completed} new photo(s) for {person_name}.")
            st.info("Open Live webcam or upload an image/video. If your box still says Unknown, add 2–4 clear enrollment photos with different expressions/angles.")

with image_tab:
    st.subheader("Image recognition with boxes")
    image_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"], key="image_file")
    if image_file:
        if st.button("Recognize image", type="primary"):
            try:
                result = post_upload("/recognize", image_file)
                st.metric("Faces found", result.get("faces_found", 0))
                st.caption(f"Processing: {result.get('processing_ms', 0)} ms · threshold {result.get('threshold')}")
                if result.get("message"):
                    st.info(result["message"])
                show_annotated(image_file.getvalue(), result.get("results", []), "Face boxes and names")
                st.json(result)
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))
        else:
            st.image(image_file.getvalue(), caption=image_file.name, use_container_width=True)

with video_tab:
    st.subheader("Video recognition with sampled frame boxes")
    st.caption("The API analyzes every configured Nth frame. The sampled frames below show the returned boxes and labels.")
    video_file = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"], key="video_file")
    if video_file:
        st.video(video_file.getvalue())
        if st.button("Analyze video", type="primary"):
            with st.spinner("Analyzing sampled frames…"):
                try:
                    video_bytes = video_file.getvalue()
                    result = post_upload("/recognize/video", video_file)
                    st.write(
                        f"Sampled frames: {result.get('sampled_frames', 0)} · "
                        f"Processing: {result.get('processing_seconds', 0)} sec · "
                        f"Sampled FPS: {result.get('sampled_fps', 0)}"
                    )
                    show_video_frames(video_bytes, result.get("results", []))
                    st.json(result)
                except (RuntimeError, ValueError) as exc:
                    st.error(str(exc))

with camera_tab:
    st.subheader("Live webcam")
    st.warning("First use Enroll Me once so the system has your reference face. A face box still appears when no identity matches.")
    if webrtc_streamer is not None:
        st.caption("Start the stream. Face boxes and the latest identity result update on the video.")
        webrtc_streamer(
            key="lfw-live-recognition",
            video_processor_factory=lambda: LiveRecognitionProcessor(api_base),
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
    else:
        st.error("Live streaming package is unavailable. Install streamlit-webrtc, then restart this app.")
        st.code("python -m pip install streamlit-webrtc")
        st.caption(WEBRTC_IMPORT_ERROR or "")
        fallback_photo = st.camera_input("Capture a webcam photo", key="fallback_live_photo")
        if fallback_photo and st.button("Recognize this photo", key="fallback_live_recognize"):
            try:
                result = post_upload("/recognize", fallback_photo)
                if result.get("message"):
                    st.info(result["message"])
                show_annotated(fallback_photo.getvalue(), result.get("results", []), "Captured face boxes")
                st.json(result)
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))

st.divider()
st.caption(
    "Recognition requires the trained checkpoint, config, and an enrolled reference photo. "
    "A scratch model trained on LFW may still confuse real webcam faces; similarity is not a probability."
)
