"""
API inferensi PredictaCoin (LK-09).

Saat startup, API menarik model dengan alias `production` dari MLflow Model
Registry (tracking server), lalu melayani prediksi tren harga
(Naik / Turun / Stabil).

Endpoint:
    GET  /health          status layanan dan model
    GET  /model-info      versi model, run, dan alamat tracking server
    POST /predict         prediksi dari fitur yang dikirim klien
    GET  /predict/latest  prediksi untuk baris terbaru (data/processed/latest.parquet)

Jalankan lokal (tracking server pada localhost:5000):
    MLFLOW_TRACKING_URI=http://localhost:5000 \
        uvicorn app:app --app-dir src/api --port 8000
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from mlflow import MlflowClient
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "predictacoin-trend-xgb")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
LATEST_PATH = Path(os.getenv(
    "LATEST_DATA_PATH", PROJECT_ROOT / "data" / "processed" / "latest.parquet"))
LOAD_RETRIES = int(os.getenv("MODEL_LOAD_RETRIES", "10"))
LOAD_WAIT_SECONDS = float(os.getenv("MODEL_LOAD_WAIT_SECONDS", "3"))

logger = logging.getLogger("api")
state = {"model": None, "info": {}, "features": [], "classes": []}


def load_classes():
    """Baca nama kelas (urutan indeks keluaran model) dari config.yaml."""
    with open(PROJECT_ROOT / "config" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["model"]["classes"]


def load_model_from_registry():
    """Muat model alias `production` dari tracking server ke memori."""
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    state.update(
        model=model,
        features=model.metadata.get_input_schema().input_names(),
        classes=load_classes(),
        info={
            "model_name": MODEL_NAME, "alias": MODEL_ALIAS,
            "version": int(version.version), "run_id": version.run_id,
            "tracking_uri": TRACKING_URI,
            "loaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })


def load_with_retry():
    """Coba memuat model beberapa kali (server mungkin baru saja siap)."""
    for attempt in range(1, LOAD_RETRIES + 1):
        try:
            load_model_from_registry()
            logger.info("Model %s versi %s dimuat dari %s", MODEL_NAME,
                        state["info"]["version"], TRACKING_URI)
            return
        except Exception as exc:  # server belum siap / model belum terdaftar
            logger.warning("Gagal memuat model (percobaan %d/%d): %s",
                           attempt, LOAD_RETRIES, exc)
            time.sleep(LOAD_WAIT_SECONDS)
    logger.error("Model tidak dapat dimuat; API berjalan tanpa model.")


@asynccontextmanager
async def lifespan(app):
    """Muat model saat aplikasi mulai."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    load_with_retry()
    yield


app = FastAPI(title="PredictaCoin Inference API", lifespan=lifespan)


class PredictRequest(BaseModel):
    """Daftar baris fitur: [{"ret_1h": 0.001, ...}, ...]."""

    instances: list[dict[str, float]]


def require_model():
    """Pastikan model sudah dimuat, jika tidak balas HTTP 503."""
    if state["model"] is None:
        raise HTTPException(503, "Model belum dimuat dari tracking server.")


def predict_frame(frame):
    """Prediksi DataFrame berisi kolom fitur; kembalikan daftar label."""
    missing = [f for f in state["features"] if f not in frame.columns]
    if missing:
        raise HTTPException(422, f"Fitur tidak lengkap: {missing}")
    pred = state["model"].predict(frame[state["features"]].astype("float64"))
    return [{"class_index": int(i), "label": state["classes"][int(i)]}
            for i in pred]


@app.get("/health")
def health():
    """Status layanan; 503 bila model belum dimuat."""
    loaded = state["model"] is not None
    body = {"status": "ok" if loaded else "degraded", "model_loaded": loaded}
    return JSONResponse(body, status_code=200 if loaded else 503)


@app.get("/model-info")
def model_info():
    """Informasi model yang sedang dilayani."""
    require_model()
    return {**state["info"], "features": state["features"],
            "classes": state["classes"]}


@app.post("/predict")
def predict(request: PredictRequest):
    """Prediksi tren dari fitur yang dikirim klien."""
    require_model()
    if not request.instances:
        raise HTTPException(422, "instances tidak boleh kosong.")
    predictions = predict_frame(pd.DataFrame(request.instances))
    return {"model_version": state["info"]["version"], "predictions": predictions}


@app.get("/predict/latest")
def predict_latest():
    """Prediksi untuk baris data terbaru (satu per koin)."""
    require_model()
    if not LATEST_PATH.exists():
        raise HTTPException(404, f"Data tidak ditemukan: {LATEST_PATH.name}")
    data = pd.read_parquet(LATEST_PATH).dropna(subset=state["features"])
    if data.empty:
        raise HTTPException(404, "Tidak ada baris dengan fitur lengkap.")
    predictions = predict_frame(data)
    return {
        "model_version": state["info"]["version"],
        "predictions": [
            {"coin_id": coin, "timestamp": str(stamp), **pred}
            for coin, stamp, pred in zip(
                data["coin_id"], data["timestamp"], predictions)],
    }
