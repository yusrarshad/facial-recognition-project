"""Streamlit UI for the local FastAPI face recognition service."""
from __future__ import annotations

import io
from typing import Any

import requests
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title="LFW Face Recognition", page_icon="👤", layout="wide")
st.title("LFW Scratch CNN Face Recognition")
st.caption("Local classroom demo · PyTorch model trained from scratch · FastAPI backend")

with st.sidebar:
    st.header("Local API")
    api_base = st.text_input("FastAPI URL", value="http://127.0.0.1:8000").strip().rstrip("/")
    refresh = st.button("Check API", use_container_width=True)
    try:
        health_response = requests.get(f"{api_base}/health", timeout=4)
        health_response.raise_for_status()
        health = health_response.json()
        if health.get("status") == "ok":
            st.success(f"Ready · {health.get('device')} · {health.get('gallery_people', 0)} enrolled")
            st.caption(f"Threshold: {health.get('threshold')}")
        else:
            st.warning(health.get("model_error") or "API is up, but no trained checkpoint is loaded.")
    except requests.RequestException as exc:
        health = {}
        st.error("Cannot reach FastAPI. Start the backend on port 8000.")
        st.caption(str(exc))
    st.divider()
    st.caption("Uploads are sent to the local API URL above. Keep enrollment photos and gallery files private.")

def post_upload(path: str, uploaded: Any, extra: dict[str, str] | None = None) -> dict[str, Any]:
    if uploaded is None:
        raise ValueError("Choose or capture a file first.")
    files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}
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

def show_annotated(image_bytes: bytes, results: list[dict[str, Any]]) -> None:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for item in results:
        x, y, w, h = item["box"]
        color = "#16a085" if item.get("matched") else "#e05b45"
        draw.rectangle((x, y, x + w, y + h), outline=color, width=max(2, image.width // 300))
        score = item.get("score")
        label = item.get("name", "Unknown")
        if score is not None:
            label += f" · {score:.3f}"
        draw.text((x + 3, max(0, y - 20)), label, fill=color, stroke_width=1, stroke_fill="white")
    st.image(image, caption="Detected faces and recognition results", use_container_width=True)

gallery_tab, enroll_tab, image_tab, video_tab, camera_tab = st.tabs(
    ["Gallery", "Enroll", "Image", "Video", "Camera capture"]
)

with gallery_tab:
    st.subheader("Enrolled people")
    if st.button("Refresh gallery"):
        try:
            response = requests.get(f"{api_base}/gallery", timeout=10)
            response.raise_for_status()
            people = response.json().get("people", [])
            if people:
                st.write(", ".join(people))
            else:
                st.info("The gallery is empty. Enroll a person to begin.")
        except requests.RequestException as exc:
            st.error(f"Could not load the gallery: {exc}")
    else:
        st.info("Press Refresh gallery to list local enrollments.")

with enroll_tab:
    st.subheader("Enroll a person")
    st.write("Use clear, consented photos. Each photo should show one face.")
    person_name = st.text_input("Person's name", max_chars=80, key="enroll_name")
    enroll_photos = st.file_uploader(
        "Choose one or more face photos", type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True, key="enroll_photos",
    )
    if st.button("Enroll photos", type="primary", disabled=not person_name or not enroll_photos):
        completed, errors = 0, []
        progress = st.progress(0.0)
        for index, photo in enumerate(enroll_photos):
            try:
                result = post_upload("/enroll", photo, {"name": person_name})
                completed += 1
                st.write(f"Enrolled {photo.name}: {result.get('images_for_person')} image(s) for {person_name}.")
            except (RuntimeError, ValueError) as exc:
                errors.append(f"{photo.name}: {exc}")
            progress.progress((index + 1) / len(enroll_photos))
        if completed:
            st.success(f"Enrolled {completed} photo(s).")
        for message in errors:
            st.error(message)

with image_tab:
    st.subheader("Recognize faces in an image")
    image_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"], key="image_file")
    if image_file:
        st.image(image_file.getvalue(), caption=image_file.name, use_container_width=True)
        if st.button("Recognize image", type="primary"):
            try:
                result = post_upload("/recognize", image_file)
                st.metric("Faces found", result.get("faces_found", 0))
                if result.get("message"):
                    st.info(result["message"])
                show_annotated(image_file.getvalue(), result.get("results", []))
                st.json(result)
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))

with video_tab:
    st.subheader("Recognize faces in a video")
    st.caption("The API samples frames using its configured stride and reports processing speed.")
    video_file = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"], key="video_file")
    if video_file:
        st.video(video_file.getvalue())
        if st.button("Analyze video", type="primary"):
            with st.spinner("Analyzing sampled frames…"):
                try:
                    result = post_upload("/recognize/video", video_file)
                    st.write(
                        f"Sampled frames: {result.get('sampled_frames', 0)} · "
                        f"Processing: {result.get('processing_seconds', 0)} sec · "
                        f"Sampled FPS: {result.get('sampled_fps', 0)}"
                    )
                    st.json(result)
                except (RuntimeError, ValueError) as exc:
                    st.error(str(exc))

with camera_tab:
    st.subheader("Capture a webcam image")
    st.caption("Streamlit captures one still photo at a time. Press the button again for another check.")
    camera_photo = st.camera_input("Take a photo", key="camera_photo")
    if camera_photo and st.button("Recognize captured photo", type="primary"):
        try:
            result = post_upload("/recognize", camera_photo)
            st.metric("Faces found", result.get("faces_found", 0))
            if result.get("message"):
                st.info(result["message"])
            show_annotated(camera_photo.getvalue(), result.get("results", []))
            st.json(result)
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))

st.divider()
st.caption(
    "The validation threshold is read from the Colab config. Similarity is not a calibrated probability. "
    "LFW results do not guarantee real-world camera performance."
)
