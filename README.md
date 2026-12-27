# End-to-End Facial Recognition System on LFW

A classroom-scale facial verification and identification project built with a **PyTorch CNN trained from scratch**. The model produces L2-normalized 128-dimensional embeddings and uses triplet loss. It uses no pretrained face recognition weights or pretrained recognition model.

## What is in this repository

- `LFW_Facial_Recognition_Scratch_CNN.ipynb`: complete Colab training/evaluation notebook.
- `backend/model.py`: CNN architecture shared with the saved checkpoint.
- `backend/app.py`: local FastAPI API for enrollment, image, video, and webcam-frame recognition.
- `streamlit_app.py`: primary Streamlit interface for enrollment and image/video/camera-capture recognition.
- `frontend/`: existing HTML, CSS, and JavaScript interface, retained as an optional alternative.
- `test.py`: small CPU smoke checks; does not train or claim accuracy.
- `requirements.txt`: Python package list.
- `.gitignore`: excludes downloaded data, trained weights, enrollment galleries, and private images.

The LFW dataset is fetched at runtime through scikit-learn. It is not stored in this repository. Trained model files and galleries are also intentionally excluded from Git.

## Train in Google Colab

1. Open the notebook from GitHub in Colab, or download it and upload it to Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or an available GPU).
3. Run the notebook from the first cell to the last. It downloads LFW and mounts Google Drive.
4. The identity split is 70% train, 15% validation, and 15% test, with no identity overlap. The validation split selects a cosine similarity threshold; the held-out test split reports verification metrics and a separate closed-set identification result.
5. The notebook saves `best_face_model.pth`, `config.json`, and `history.json` under `MyDrive/LFW_Face_Project`.
6. For local serving, download **only** the checkpoint and config from your Drive folder and place them in a local `models/` directory at the repository root. Do not commit them.

No accuracy or ROC-AUC is provided here because the notebook has not been run as part of this repository update. Report the values produced by your own Colab run.

## Local setup

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

The notebook uses Colab's installed PyTorch. For local GPU inference, install a PyTorch build matching your CUDA setup from the official PyTorch installation selector.

Copy the Colab artifacts to:

```text
models/
├── best_face_model.pth
└── config.json
```

Then start the API:

```bash
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to inspect the API. Start the Streamlit interface in a second terminal:

```bash
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). The app calls the local FastAPI service at `http://127.0.0.1:8000`. It supports a one-time webcam enrollment, image recognition with drawn boxes, sampled video recognition with annotated frame previews, and a live webcam stream with continuously refreshed boxes. The Enroll Me tab captures one reference photo (optional extra enrollment photos improve stability). Start the live webcam tab after enrollment. The retained optional HTML interface is still available. To use that alternative, run `python -m http.server 5500 --directory frontend` in another terminal and open `http://127.0.0.1:5500`.

## API routes

- `GET /health`: service/model status, device, threshold, gallery count.
- `GET /gallery`: enrolled names.
- `POST /enroll`: multipart `name` and `file`; enrolls the largest detected face.
- `POST /recognize`: multipart image; returns face boxes, candidate scores, and match/Unknown decisions.
- `POST /recognize/video`: multipart video; samples frames at the configured stride.

The Streamlit UI is the recommended frontend. Its live webcam view uses `streamlit-webrtc` and asks the browser for camera permission. The detector is OpenCV's Haar cascade. It detects/crops faces; it is not a pretrained face recognition model. Input photos from ordinary cameras may differ from LFW's aligned crops, so recognition can be unreliable without suitable cropping and lighting.

The threshold is selected on validation data in the notebook. The API reads it from `models/config.json`; do not tune it on final test data. Similarity scores are not calibrated probabilities. The gallery uses local embeddings, stored in the ignored `models/gallery.json` file.

## Checks

Run the smoke tests without a trained checkpoint:

```bash
python test.py
```

The model shape and normalization checks run locally. The API health test reports that inference is unavailable until a Colab checkpoint and config are copied into `models/`.

## Limits and privacy

LFW is a small research dataset of mostly aligned, grayscale public figures. An identity-disjoint split checks generalization to unseen LFW identities, but does not establish performance on real-world images, cameras, lighting, or all demographic groups. Verification and identification answer different questions; the notebook evaluates them separately.

Enrollment photos and embeddings are biometric information. Keep them local, use consented demo images, and do not upload them to GitHub. The repository ignores common image/video files, model checkpoints, and the enrollment gallery. Review `git status` before committing any local artifact.

## Author

Yusra Arshad  
Institute of Space Technology, Islamabad  
Computing Department
