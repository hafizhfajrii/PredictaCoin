"""
Generator beban untuk simulasi trafik dan drift (LK-11).

Mengirim permintaan ke endpoint /invocations (default: gateway port 8080) dengan
baris data nyata yang diambil acak dari data/processed/features.parquet.

Mode:
    normal : data apa adanya (kondisi sehat, distribusi mirip data latih)
    drift  : sebagian fitur digeser (RSI naik, volatilitas membesar) untuk
             mensimulasikan perubahan kondisi pasar / data drift

Jalankan dari root proyek:
    python serving/load_generator.py --mode normal --rps 10 --duration 90
    python serving/load_generator.py --mode drift  --rps 10 --duration 90
"""

import argparse
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NON_FEATURE_COLS = {"timestamp", "coin_id", "price_usd", "future_return_pct", "label"}
DRIFT_SHIFT = {  # fitur: (operasi, nilai)
    "rsi_14": ("add", 25.0),
    "ret_std_24h": ("mul", 3.0),
    "ret_6h": ("mul", 3.0),
    "price_vs_ma24": ("add", 0.03),
}


def load_rows(path):
    """Baca seluruh baris fitur sebagai sumber sampel trafik."""
    df = pd.read_parquet(path)
    features = [c for c in df.columns if c not in NON_FEATURE_COLS]
    df = df.dropna(subset=features)
    return df[features].astype("float64").reset_index(drop=True)


def apply_drift(rows):
    """Geser nilai fitur tertentu untuk mensimulasikan drift."""
    rows = rows.copy()
    for name, (operation, value) in DRIFT_SHIFT.items():
        if name in rows.columns:
            rows[name] = rows[name] + value if operation == "add" else rows[name] * value
    return rows


def send(url, records):
    """Kirim satu permintaan; kembalikan (sukses, durasi detik)."""
    body = json.dumps({"dataframe_records": records}).encode("utf-8")
    request = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
            return response.status == 200, time.perf_counter() - started
    except (urllib.error.URLError, OSError):
        return False, time.perf_counter() - started


def parse_args(argv=None):
    """Parse argumen CLI."""
    parser = argparse.ArgumentParser(description="Generator beban untuk /invocations.")
    parser.add_argument("--url", default="http://localhost:8080/invocations")
    parser.add_argument("--mode", choices=("normal", "drift"), default="normal")
    parser.add_argument("--rps", type=float, default=10.0, help="permintaan per detik")
    parser.add_argument("--duration", type=float, default=60.0, help="detik")
    parser.add_argument("--batch", type=int, default=3, help="baris data per permintaan")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data", default=str(ROOT / "data" / "processed" / "features.parquet"))
    return parser.parse_args(argv)


def main(argv=None):
    """Entry point. Mengembalikan exit code (0 = sukses, 1 = gagal)."""
    args = parse_args(argv)
    try:
        rows = load_rows(args.data)
    except (OSError, ValueError) as exc:
        print(f"Gagal membaca data: {exc}", file=sys.stderr)
        return 1
    if args.mode == "drift":
        rows = apply_drift(rows)

    stats = {"ok": 0, "error": 0, "latency": 0.0}
    lock = threading.Lock()

    def task():
        sample = rows.sample(n=args.batch, replace=True).to_dict(orient="records")
        success, elapsed = send(args.url, sample)
        with lock:
            stats["ok" if success else "error"] += 1
            stats["latency"] += elapsed

    print(f"Mode {args.mode}: {args.rps} req/s selama {args.duration:.0f} detik ke {args.url}")
    started = time.time()
    interval = 1.0 / args.rps
    next_report = started + 10
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        next_send = started
        while time.time() - started < args.duration:
            pool.submit(task)
            next_send += interval * random.uniform(0.8, 1.2)
            time.sleep(max(0.0, next_send - time.time()))
            if time.time() >= next_report:
                print(f"  {time.time() - started:5.0f} dtk | berhasil {stats['ok']} | "
                      f"gagal {stats['error']}")
                next_report += 10
    total = stats["ok"] + stats["error"]
    average_ms = 1000 * stats["latency"] / total if total else 0.0
    print(f"Selesai: {total} permintaan, {stats['ok']} berhasil, {stats['error']} gagal, "
          f"rata-rata {average_ms:.1f} ms")
    return 0 if stats["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
