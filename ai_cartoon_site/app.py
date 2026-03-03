import os
import uuid
import subprocess

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(APP_DIR, "static")
UPLOAD_DIR = os.path.join(APP_DIR, "uploads")
OUTPUT_DIR = os.path.join(APP_DIR, "outputs")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI()
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# >>> СЛОЖИ ТУК ПЪТЯ ОТ "where ffmpeg"
FFMPEG_EXE = r"ffmpeg"  # пример: r"C:\Users\...\ffmpeg.exe"


def _color_quantization_kmeans(img_bgr: np.ndarray, k: int = 8) -> np.ndarray:
    Z = img_bgr.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers)
    return centers[labels.flatten()].reshape(img_bgr.shape)


def cartoon_effect(frame: np.ndarray) -> np.ndarray:
    smooth = cv2.bilateralFilter(frame, d=9, sigmaColor=120, sigmaSpace=120)
    quant = _color_quantization_kmeans(smooth, k=7)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,9,2)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.bitwise_and(quant, edges)


def anime_effect(frame: np.ndarray) -> np.ndarray:
    smooth = cv2.bilateralFilter(frame, d=11, sigmaColor=160, sigmaSpace=160)
    smooth = cv2.GaussianBlur(smooth, (3, 3), 0)

    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.35, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * 1.10, 0, 255)
    vivid = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    quant = _color_quantization_kmeans(vivid, k=10)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 60, 140)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    edges = cv2.bitwise_not(edges)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    return cv2.bitwise_and(quant, edges)


def apply_style(frame: np.ndarray, model: str) -> np.ndarray:
    return anime_effect(frame) if model == "Anime" else cartoon_effect(frame)


def convert_avi_to_mp4_h264(avi_path: str, mp4_path: str) -> tuple[bool, str]:
    try:
        p = subprocess.run(
            [FFMPEG_EXE, "-y", "-i", avi_path, "-vcodec", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4_path],
            capture_output=True,
            text=True
        )
        if p.returncode != 0:
            return False, (p.stderr[-800:] if p.stderr else "ffmpeg failed")
        return True, ""
    except Exception as e:
        return False, str(e)


@app.get("/")
def home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.post("/process")
async def process(video: UploadFile = File(...), model: str = Form("Cartoon")):
    job_id = str(uuid.uuid4())
    safe_name = (video.filename or "input").replace("/", "_").replace("\\", "_")
    in_path = os.path.join(UPLOAD_DIR, f"{job_id}_{safe_name}")

    with open(in_path, "wb") as f:
        f.write(await video.read())

    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        return JSONResponse({"error": "Cannot open uploaded video."}, status_code=400)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if w <= 0 or h <= 0:
        cap.release()
        return JSONResponse({"error": "Invalid video dimensions."}, status_code=400)

    avi_path = os.path.join(OUTPUT_DIR, f"{job_id}.avi")
    mp4_path = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(avi_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        cap.release()
        return JSONResponse({"error": "Cannot create output writer."}, status_code=500)

    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(apply_style(frame, model).astype(np.uint8))
        frames += 1

    cap.release()
    writer.release()

    ok, err = convert_avi_to_mp4_h264(avi_path, mp4_path)
    if not ok:
        return JSONResponse({
            "error": "ffmpeg conversion failed",
            "details": err,
            "hint": "Run `where ffmpeg` and put the absolute path into FFMPEG_EXE in app.py"
        }, status_code=500)

    return {"frames": frames, "output_url": f"/file/{job_id}.mp4"}


@app.get("/file/{name}")
def get_file(name: str):
    path = os.path.join(OUTPUT_DIR, name)
    if name.lower().endswith(".mp4"):
        return FileResponse(path, media_type="video/mp4")
    return FileResponse(path)