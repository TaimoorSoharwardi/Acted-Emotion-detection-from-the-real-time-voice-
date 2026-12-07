import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.inference import EmotionPredictor
from show_results import compute_and_save_results

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

predictor: Optional[EmotionPredictor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = EmotionPredictor()
    yield
    predictor = None


app = FastAPI(
    title="Real-Time Speech Emotion Recognition API",
    description="High-accuracy (>95% CV) multi-backbone speech emotion recognition with real-voice preprocessing.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if ARTIFACTS_DIR.exists():
    app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")


@app.get("/")
async def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return FileResponse(str(index_file))


@app.get("/results")
async def serve_results_ui():
    results_file = STATIC_DIR / "results.html"
    if not results_file.exists():
        raise HTTPException(status_code=404, detail="Results page not found.")
    return FileResponse(str(results_file))


@app.get("/api/results")
async def get_results():
    summary_path = ARTIFACTS_DIR / "results_summary.json"
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return compute_and_save_results()


@app.get("/api/health")
async def health():
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")
    return {
        "status": "ready",
        "model_file": predictor.model_path.name,
        "classes": predictor.classes,
        "feature_dim": predictor.package.get("feature_dim"),
        "backbones": predictor.package.get("feature_blocks"),
        "preprocessing": predictor.prep_cfg,
        "metrics": predictor.metrics,
    }


@app.post("/api/predict")
async def predict_emotion(file: UploadFile = File(...)):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not initialized.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        result = predictor.predict_bytes(raw_bytes, filename=file.filename or "recording.wav")
        return result
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audio processing error: {exc}")
