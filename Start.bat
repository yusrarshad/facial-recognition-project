@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
python -c "import torch,cv2,fastapi,streamlit,multipart,uvicorn,requests,PIL; assert hasattr(cv2,'CascadeClassifier')"
if errorlevel 1 (
 echo Install dependencies in this folder with python -m pip install -r requirements.txt
 pause
 exit /b 1
)
python -c "import requests; from pathlib import Path; r=requests.get('http://127.0.0.1:8000/health',timeout=1); j=r.json(); assert j.get('status')=='ok' and Path(j.get('model_path','')).resolve()==Path('models/best_face_model.pth').resolve()"
if errorlevel 1 (
 python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',8000)); s.close()"
 if errorlevel 1 (
  echo Port 8000 is busy with another API. Close that API terminal with Ctrl+C, then run Start.bat again.
  pause
  exit /b 1
 )
 start "Face API" cmd /k python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
 python -c "import time; time.sleep(4)"
) else (
 echo Reusing this FaceStudio folder's running API on port 8000.
)
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
pause

