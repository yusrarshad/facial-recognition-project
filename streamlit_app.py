"""Streamlit UI for the local FastAPI face recognition service."""
from __future__ import annotations

import io
import base64
from typing import Any

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

import time

st.set_page_config(page_title="Face Studio", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1080px;padding-top:3rem}
h1,h2,h3 {letter-spacing:-.035em}
[data-testid="stSidebar"] {border-right:1px solid #2c3b49}
[data-testid="stSidebar"] [role="radiogroup"] {gap:5px}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:9px 14px;border-radius:10px;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#21413f;color:#80f2d8}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #537082;padding:24px;border-radius:14px}
[data-testid="stBaseButton-primary"] {color:#08211f;font-weight:700}
.brand {font-size:23px;font-weight:750;letter-spacing:-.7px;margin-bottom:22px}
.brand span {color:#50ddbe}
.kicker {color:#61d9bf;letter-spacing:2px;font-size:11px;font-weight:700}
</style>
""", unsafe_allow_html=True)
with st.sidebar:
    st.markdown('<div class="brand"><span>?</span> Face Studio</div>', unsafe_allow_html=True)
    mode = st.radio("Workspace", ["Enrol", "Gallery", "Image", "Video", "Live webcam"])
    st.divider()
    api_base = "http://127.0.0.1:8000"
    try:
        response = requests.get(api_base + "/health", timeout=4)
        response.raise_for_status()
        health = response.json()
        if health["status"] != "ok":
            st.error(health.get("model_error") or "Model unavailable")
            st.button("Retry")
            st.stop()
    except requests.RequestException:
        st.error("Waiting for the local API on port 8000. Start it with Start.bat.")
        st.button("Retry")
        st.stop()
    st.caption("?  Model ready  �  " + health["device"].upper())
    count = st.empty()
    count.metric("Enrolled people", health["gallery_people"])
    st.caption(f"Cosine similarity � {health['threshold']:.2f}")
    if mode == "Live webcam":
        camera_index = st.selectbox("Camera index", [0,1,2])
        skip = st.slider("Recognize every Nth frame", 2, 4, 3)
    st.caption("Local demo � Use photos with permission. Matches can be wrong.")

st.markdown('<div class="kicker">FACE STUDIO &nbsp; / &nbsp; WORKSPACE</div>', unsafe_allow_html=True)
st.title({"Enrol":"Enrol a person", "Gallery":"Face gallery", "Image":"Image recognition",
          "Video":"Video recognition", "Live webcam":"Live webcam"}[mode])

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
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    draw = ImageDraw.Draw(image)
    for item in results:
        x, y, w, h = item["box"]
        color = "#16a085" if item.get("matched") else "#e05b45"
        draw.rectangle((x, y, x + w, y + h), outline=color, width=max(2, image.width // 300))
        score = item.get("score")
        label = item.get("name", "Unknown")
        if score is not None:
            label += f" � {score:.3f}"
        draw.text((x + 3, max(0, y - 20)), label, fill=color, stroke_width=1, stroke_fill="white")
    st.image(image, caption="Detected faces and recognition results", use_container_width=True)

def refresh_count():
    try:
        count.metric("Enrolled people", requests.get(api_base+"/gallery", timeout=4).json()["count"])
    except (requests.RequestException, KeyError):
        pass

if mode == "Gallery":
    st.caption("People saved on this laptop")
    try:
        response = requests.get(api_base + "/gallery", timeout=5)
        response.raise_for_status()
        people = response.json()["people"]
        if not people:
            st.info("Open Enrol to add your first person.")
        columns = st.columns(3)
        for i, name in enumerate(people):
            with columns[i % 3].container(border=True):
                st.caption(f"PROFILE  {i+1:02d}")
                st.text(name)
        if len(people) > 1:
            st.divider()
            st.subheader("Combine duplicate entries")
            st.caption("Use this only when two labels belong to the same person. All enrolled samples are kept.")
            default_keep = max(people, key=lambda value: (len(value), value.casefold()))
            keep_name = st.selectbox("Keep this name", people, index=people.index(default_keep), key="merge_keep")
            merge_options = [name for name in people if name != keep_name]
            merge_name = st.selectbox("Combine this entry into it", merge_options, key="merge_source")
            confirm = st.checkbox("I confirmed both entries belong to the same person.", key="merge_confirm")
            if st.button("Combine selected entries", type="primary", disabled=not confirm):
                try:
                    response = requests.post(
                        api_base + "/gallery/merge",
                        json={"keep_name": keep_name, "merge_name": merge_name}, timeout=10,
                    )
                    payload = response.json()
                    if not response.ok:
                        raise RuntimeError(payload.get("detail", "Merge failed."))
                    st.success(f"Combined {merge_name} into {keep_name}; kept {payload['images_for_person']} photos.")
                    st.rerun()
                except (requests.RequestException, ValueError, RuntimeError) as error:
                    st.error(str(error))
    except requests.RequestException as error:
        st.error(str(error))

if mode == "Enrol":
    st.caption("Add 3-5 different photos with one clear face each. Use the same name for each person's photos.")
    person_name = st.text_input("Name", max_chars=80, placeholder="Enter full name").strip()
    consent = st.checkbox("I have permission to enrol this person.")
    source = st.radio("Reference photos", ["Upload photos", "Use camera"], horizontal=True)
    if source == "Use camera":
        photo = st.camera_input("Take a reference photo")
        enroll_photos = [photo] if photo else []
    else:
        enroll_photos = st.file_uploader("Reference photos", ["jpg","jpeg","png","webp"], accept_multiple_files=True)
    if st.button("Add to gallery", type="primary", disabled=not (consent and person_name and enroll_photos)):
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
            refresh_count()
            st.success(f"Enrolled {completed} photo(s).")
        for message in errors:
            st.error(message)

if mode == "Image":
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
                with st.expander("View results"):
                    st.json(result)
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))

if mode == "Video":
    st.caption("The API samples frames using its configured stride and reports processing speed.")
    video_file = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"], key="video_file")
    if video_file:
        st.video(video_file.getvalue())
        if st.button("Analyze video", type="primary"):
            with st.spinner("Analyzing sampled frames."):
                try:
                    result = post_upload("/recognize/video", video_file)
                    st.write(
                        f"Sampled frames: {result.get('sampled_frames', 0)} � "
                        f"Processing: {result.get('processing_seconds', 0)} sec � "
                        f"Sampled FPS: {result.get('sampled_fps', 0)}"
                    )
                    with st.expander("View results"):
                        st.json(result)
                except (RuntimeError, ValueError) as exc:
                    st.error(str(exc))

if mode == "Live webcam":
    st.caption("Use the camera connected to this computer. Allow Windows camera access and close other camera apps.")
    start_live = st.toggle("Start live recognition", key="start_live")
    if start_live:
        @st.fragment(run_every=0.20)
        def live_camera():
            import cv2

            camera = st.session_state.get("_face_camera")
            if camera is None or not camera.isOpened():
                camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
                if not camera.isOpened():
                    camera.release()
                    camera = cv2.VideoCapture(camera_index, cv2.CAP_ANY)
                if not camera.isOpened():
                    camera.release()
                    st.session_state["_face_camera"] = None
                    st.error("Camera did not open. Check Windows camera permission, close Camera/Zoom, then try index 1.")
                    st.stop()
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                st.session_state["_face_camera"] = camera
                st.session_state["_face_seen"] = 0
                st.session_state["_face_results"] = []
            ok, frame = camera.read()
            if not ok:
                camera.release()
                st.session_state["_face_camera"] = None
                st.error("Camera opened but returned no frame. Try another camera index.")
                st.stop()
            seen = st.session_state.get("_face_seen", 0)
            faces = st.session_state.get("_face_results", [])
            if seen % skip == 0:
                success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if success:
                    try:
                        response = requests.post(
                            api_base + "/recognize",
                            files={"file": ("webcam.jpg", encoded.tobytes(), "image/jpeg")}, timeout=8,
                        )
                        payload = response.json()
                        if response.ok:
                            faces = payload.get("results", [])
                            st.session_state["_face_results"] = faces
                            st.session_state["_face_status"] = (
                                f"{payload.get('faces_found', 0)} face(s) � {payload.get('processing_ms', 0)} ms/check"
                            )
                        else:
                            st.session_state["_face_status"] = payload.get("detail", "Recognition request failed.")
                    except (requests.RequestException, ValueError) as error:
                        st.session_state["_face_status"] = f"API request failed: {error}"
            for face in faces:
                x, y, w, h = map(int, face["box"])
                matched = face.get("matched", False)
                color = (80, 210, 160) if matched else (70, 110, 245)
                label = face.get("name", "Unknown")
                if face.get("score") is not None:
                    label += f"  {face['score']:.2f}"
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, max(24, y-8)), cv2.FONT_HERSHEY_SIMPLEX, .62, color, 2)
            st.session_state["_face_seen"] = seen + 1
            st.caption(st.session_state.get("_face_status", "Opening webcam."))
            # Inline JPEG avoids stale /media URLs during rapid fragment updates.
            shown, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if shown:
                image_data = base64.b64encode(jpeg.tobytes()).decode("ascii")
                st.markdown(
                    f'<img src="data:image/jpeg;base64,{image_data}" '
                    'style="width:100%;height:auto;border-radius:12px;" />',
                    unsafe_allow_html=True,
                )

        live_camera()
    else:
        camera = st.session_state.pop("_face_camera", None)
        if camera is not None:
            camera.release()
        st.session_state.pop("_face_results", None)
        st.session_state.pop("_face_seen", None)
        st.session_state.pop("_face_status", None)
        st.info("Turn on live recognition to show live video with face boxes and names.")
        st.caption("For one still photo, use Image mode.")

