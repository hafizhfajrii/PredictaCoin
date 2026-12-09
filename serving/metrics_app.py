"""
Server model MLflow dengan endpoint /metrics untuk Prometheus (LK-11).

Aplikasi ini memakai server skoring MLflow yang sama dengan `mlflow models serve`
(endpoint /ping, /health, /version, /invocations tidak berubah), lalu menambahkan:

    * Metrik operasional : jumlah dan latensi permintaan, permintaan yang sedang
                           diproses, serta CPU dan memori proses
    * Metrik model       : jumlah prediksi per kelas dan tingkat keyakinan prediksi
    * Deteksi drift      : PSI (Population Stability Index) tiap fitur pada
                           jendela data terbaru terhadap distribusi data latih
                           (serving/reference.json, dibuat oleh make_reference.py)

Tidak ada dependensi tambahan: format Prometheus ditulis sendiri karena
prometheus_client tidak ikut terpasang pada image build-docker.

Dijalankan oleh docker-compose.yaml (entrypoint pada layanan model-serve):
    python -m uvicorn metrics_app:app --host 0.0.0.0 --port 8080 --workers 1
"""

import json
import logging
import math
import os
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from mlflow.pyfunc.scoring_server import init, load_model_with_mlflow_config
from starlette.responses import Response

MODEL_PATH = os.getenv("MLFLOW_MODEL_PATH", "/opt/ml/model")
REFERENCE_PATH = Path(os.getenv("REFERENCE_PATH", "/opt/serving/reference.json"))
DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", "300"))
DRIFT_MIN_SAMPLES = int(os.getenv("DRIFT_MIN_SAMPLES", "100"))
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
CONFIDENCE_BUCKETS = (0.34, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0)
KNOWN_ENDPOINTS = ("/invocations", "/ping", "/health", "/version")
PSI_EPSILON = 1e-4

logger = logging.getLogger("metrics_app")


# --------------------------------------------------------------------------
# Pustaka metrik Prometheus minimal (Counter, Gauge, Histogram)
# --------------------------------------------------------------------------
def _escape(value):
    """Escape nilai label sesuai format teks Prometheus."""
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt_labels(pairs):
    """Format daftar (nama, nilai) menjadi {a="b",c="d"} (kosong bila tidak ada)."""
    if not pairs:
        return ""
    return "{" + ",".join(f'{name}="{_escape(value)}"' for name, value in pairs) + "}"


def _fmt_value(value):
    """Format angka: +Inf, NaN, atau representasi float."""
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if math.isnan(value):
        return "NaN"
    return repr(float(value))


class _Metric:
    """Dasar metrik berlabel dengan penyimpanan nilai yang aman antar-thread."""

    kind = "untyped"

    def __init__(self, name, documentation, labelnames=()):
        self.name = name
        self.documentation = documentation
        self.labelnames = tuple(labelnames)
        self._lock = threading.Lock()
        self._values = {}

    def _key(self, labels):
        return tuple(str(labels[name]) for name in self.labelnames)

    def _pairs(self, key):
        return list(zip(self.labelnames, key))

    def header(self):
        return [f"# HELP {self.name} {self.documentation}", f"# TYPE {self.name} {self.kind}"]


class Counter(_Metric):
    """Nilai yang hanya naik."""

    kind = "counter"

    def inc(self, amount=1.0, **labels):
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def render(self):
        with self._lock:
            items = sorted(self._values.items())
        lines = self.header()
        lines += [f"{self.name}{_fmt_labels(self._pairs(k))} {_fmt_value(v)}" for k, v in items]
        return lines


class Gauge(_Metric):
    """Nilai yang dapat naik dan turun."""

    kind = "gauge"

    def set(self, value, **labels):
        with self._lock:
            self._values[self._key(labels)] = float(value)

    def inc(self, amount=1.0, **labels):
        key = self._key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def dec(self, amount=1.0, **labels):
        self.inc(-amount, **labels)

    def render(self):
        with self._lock:
            items = sorted(self._values.items())
        lines = self.header()
        lines += [f"{self.name}{_fmt_labels(self._pairs(k))} {_fmt_value(v)}" for k, v in items]
        return lines


class Histogram(_Metric):
    """Distribusi nilai dalam bucket kumulatif (le), disertai _sum dan _count."""

    kind = "histogram"

    def __init__(self, name, documentation, buckets, labelnames=()):
        super().__init__(name, documentation, labelnames)
        self.buckets = tuple(buckets)

    def observe(self, value, **labels):
        key = self._key(labels)
        with self._lock:
            state = self._values.setdefault(
                key, {"buckets": [0] * len(self.buckets), "sum": 0.0, "count": 0})
            for i, upper in enumerate(self.buckets):
                if value <= upper:
                    state["buckets"][i] += 1
            state["sum"] += float(value)
            state["count"] += 1

    def render(self):
        with self._lock:
            items = sorted((k, {"buckets": list(v["buckets"]), "sum": v["sum"],
                                "count": v["count"]}) for k, v in self._values.items())
        lines = self.header()
        for key, state in items:
            base = self._pairs(key)
            for upper, count in zip(self.buckets, state["buckets"]):
                lines.append(f"{self.name}_bucket{_fmt_labels(base + [('le', _fmt_value(upper))])}"
                             f" {count}")
            lines.append(f"{self.name}_bucket{_fmt_labels(base + [('le', '+Inf')])} "
                         f"{state['count']}")
            lines.append(f"{self.name}_sum{_fmt_labels(base)} {_fmt_value(state['sum'])}")
            lines.append(f"{self.name}_count{_fmt_labels(base)} {state['count']}")
        return lines


REQUESTS = Counter("model_requests_total", "Jumlah permintaan HTTP.", ("endpoint", "status"))
LATENCY = Histogram("model_request_duration_seconds", "Latensi permintaan HTTP (detik).",
                    LATENCY_BUCKETS, ("endpoint",))
IN_PROGRESS = Gauge("model_requests_in_progress", "Permintaan yang sedang diproses.")
PREDICTIONS = Counter("model_predictions_total", "Jumlah prediksi per kelas.", ("label",))
ROWS = Counter("model_inference_rows_total", "Jumlah baris data yang diprediksi.")
CONFIDENCE = Histogram("model_prediction_confidence",
                       "Probabilitas tertinggi (keyakinan) tiap prediksi.", CONFIDENCE_BUCKETS)
MODEL_INFO = Gauge("model_info", "Informasi model yang dilayani.", ("model_uuid", "run_id"))
METRICS = (REQUESTS, LATENCY, IN_PROGRESS, PREDICTIONS, ROWS, CONFIDENCE, MODEL_INFO)


def process_metrics():
    """Metrik CPU dan memori proses dari /proc (hanya Linux)."""
    lines = []
    try:
        fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
        ticks = os.sysconf("SC_CLK_TCK")
        cpu_seconds = (int(fields[11]) + int(fields[12])) / ticks
        rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        lines += ["# HELP process_cpu_seconds_total Total waktu CPU proses (detik).",
                  "# TYPE process_cpu_seconds_total counter",
                  f"process_cpu_seconds_total {_fmt_value(cpu_seconds)}",
                  "# HELP process_resident_memory_bytes Memori residen proses (byte).",
                  "# TYPE process_resident_memory_bytes gauge",
                  f"process_resident_memory_bytes {rss}"]
    except (OSError, IndexError, ValueError):
        pass
    return lines


# --------------------------------------------------------------------------
# Deteksi drift: PSI fitur terhadap distribusi data latih
# --------------------------------------------------------------------------
def compute_psi(values, inner_edges, expected):
    """PSI antara nilai terbaru dan proporsi bin referensi."""
    bins = np.searchsorted(np.asarray(inner_edges), np.asarray(values), side="right")
    counts = np.bincount(bins, minlength=len(expected)).astype(float)
    actual = np.clip(counts / counts.sum(), PSI_EPSILON, None)
    reference = np.clip(np.asarray(expected, dtype=float), PSI_EPSILON, None)
    return float(np.sum((actual - reference) * np.log(actual / reference)))


class DriftTracker:
    """Menyimpan jendela nilai fitur terbaru dan menghitung PSI-nya."""

    def __init__(self, reference):
        self.reference = reference.get("features", {})
        self.windows = {name: deque(maxlen=DRIFT_WINDOW) for name in self.reference}
        self._lock = threading.Lock()

    def update(self, frame):
        """Tambahkan nilai fitur dari DataFrame masukan ke jendela."""
        with self._lock:
            for name, window in self.windows.items():
                if name in frame.columns:
                    values = pd.to_numeric(frame[name], errors="coerce").dropna()
                    window.extend(values.astype(float).tolist())

    def snapshot(self):
        """Kembalikan {fitur: (psi, jumlah_sampel)} untuk jendela yang cukup besar."""
        result = {}
        with self._lock:
            copies = {name: list(window) for name, window in self.windows.items()}
        for name, values in copies.items():
            if len(values) >= DRIFT_MIN_SAMPLES:
                ref = self.reference[name]
                result[name] = (compute_psi(values, ref["edges"], ref["expected"]), len(values))
        return result

    def render(self):
        """Keluarkan gauge feature_psi dan feature_window_size."""
        snap = self.snapshot()
        lines = ["# HELP feature_psi PSI fitur pada jendela data terbaru terhadap data latih.",
                 "# TYPE feature_psi gauge"]
        lines += [f'feature_psi{{feature="{_escape(n)}"}} {_fmt_value(p)}'
                  for n, (p, _) in sorted(snap.items())]
        lines += ["# HELP feature_window_size Jumlah nilai pada jendela drift.",
                  "# TYPE feature_window_size gauge"]
        lines += [f'feature_window_size{{feature="{_escape(n)}"}} {c}'
                  for n, (_, c) in sorted(snap.items())]
        return lines


def load_reference():
    """Muat distribusi referensi; kosong bila file tidak ada (drift dinonaktifkan)."""
    try:
        return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Referensi drift tidak ditemukan di %s; deteksi drift nonaktif.",
                       REFERENCE_PATH)
        return {}


# --------------------------------------------------------------------------
# Instrumentasi model dan aplikasi
# --------------------------------------------------------------------------
def instrument(model, tracker, classes):
    """Bungkus model.predict agar mencatat prediksi, keyakinan, dan data masukan."""
    original_predict = model.predict
    xgb_model = getattr(getattr(model, "_model_impl", None), "xgb_model", None)
    features = model.metadata.get_input_schema().input_names()

    def record(data, predictions):
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        tracker.update(frame)
        indices = np.asarray(predictions).ravel()
        ROWS.inc(len(indices))
        for index in indices:
            PREDICTIONS.inc(label=classes[int(index)])
        if xgb_model is not None and hasattr(xgb_model, "predict_proba"):
            proba = xgb_model.predict_proba(frame[features].astype("float64"))
            for value in np.max(proba, axis=1):
                CONFIDENCE.observe(float(value))

    def predict(data, params=None):
        predictions = original_predict(data, params=params)
        try:
            record(data, predictions)
        except Exception:  # pemantauan tidak boleh mengganggu inferensi
            logger.exception("Gagal mencatat metrik prediksi.")
        return predictions

    model.predict = predict


def create_app():
    """Muat model, pasang instrumentasi, dan tambahkan /metrics."""
    reference = load_reference()
    classes = reference.get("classes", ["Naik", "Turun", "Stabil"])
    tracker = DriftTracker(reference)

    model = load_model_with_mlflow_config(MODEL_PATH)
    instrument(model, tracker, classes)
    MODEL_INFO.set(1, model_uuid=getattr(model.metadata, "model_uuid", "unknown"),
                   run_id=getattr(model.metadata, "run_id", None) or "unknown")
    app = init(model)

    @app.middleware("http")
    async def metrics_middleware(request, call_next):
        path = request.url.path
        if path == "/metrics":
            return await call_next(request)
        endpoint = path if path in KNOWN_ENDPOINTS else "other"
        IN_PROGRESS.inc()
        started = time.perf_counter()
        status = "500"
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            LATENCY.observe(time.perf_counter() - started, endpoint=endpoint)
            REQUESTS.inc(endpoint=endpoint, status=status)
            IN_PROGRESS.dec()

    @app.get("/metrics")
    async def metrics():
        lines = []
        for metric in METRICS:
            lines += metric.render()
        lines += tracker.render() + process_metrics()
        return Response("\n".join(lines) + "\n",
                        media_type="text/plain; version=0.0.4; charset=utf-8")

    return app


app = create_app()
