"""
Membuat payload JSON untuk menguji endpoint /invocations (LK-10).

Jalankan dari root proyek:
    python serving/make_payload.py
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NON_FEATURE_COLS = {"timestamp", "coin_id",
                    "price_usd", "future_return_pct", "label"}


def build_payload(data_path, rows):
    df = pd.read_parquet(data_path)
    features = [c for c in df.columns if c not in NON_FEATURE_COLS]
    frame = df.dropna(subset=features).tail(rows)
    if frame.empty:
        raise ValueError("Tidak ada baris dengan fitur lengkap.")
    records = frame[features].astype("float64").to_dict(orient="records")
    meta = list(zip(frame["coin_id"], frame["timestamp"].astype(str)))
    return {"dataframe_records": records}, meta


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Buat payload uji untuk /invocations.")
    parser.add_argument("--data", default=str(ROOT /
                        "data" / "processed" / "latest.parquet"))
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument(
        "--out", default=str(ROOT / "serving" / "payload.json"))
    return parser.parse_args(argv)


def main(argv=None):
    """Entry point. Mengembalikan exit code (0 = sukses, 1 = gagal)."""
    args = parse_args(argv)
    try:
        payload, meta = build_payload(args.data, args.rows)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Gagal: {exc}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(payload), encoding="utf-8")
    n_features = len(payload["dataframe_records"][0])
    print(
        f"Payload disimpan: {args.out} ({len(meta)} baris, {n_features} fitur)")
    for coin, stamp in meta:
        print(f"  {coin} @ {stamp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
