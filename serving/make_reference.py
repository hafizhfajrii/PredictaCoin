"""
Membuat distribusi referensi untuk deteksi drift (LK-11).

Referensi diambil dari 80% data tertua pada data/processed/features.parquet
(periode data latih). Untuk tiap fitur yang dipantau disimpan batas desil
(9 batas dalam, sehingga 10 bin) dan proporsi data per bin. Hasilnya ditulis ke
serving/reference.json dan dibaca oleh metrics_app.py di tiap replika.

Jalankan dari root proyek:
    python serving/make_reference.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
MONITORED_FEATURES = ("ret_1h", "ret_6h", "ret_std_24h", "rsi_14", "price_vs_ma24",
                      "vol_chg_24h")
N_BINS = 10
TRAIN_FRACTION = 0.8


def build_reference(df, features, classes):
    """Hitung batas bin dan proporsi referensi tiap fitur."""
    df = df.sort_values("timestamp")
    train = df.iloc[: int(len(df) * TRAIN_FRACTION)]
    reference = {"source": "data/processed/features.parquet (80% data tertua)",
                 "rows": int(len(train)), "classes": classes, "features": {}}
    quantiles = np.linspace(0, 1, N_BINS + 1)[1:-1]
    for name in features:
        values = pd.to_numeric(train[name], errors="coerce").dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, quantiles))
        bins = np.searchsorted(edges, values, side="right")
        expected = np.bincount(bins, minlength=len(edges) + 1) / len(values)
        reference["features"][name] = {"edges": edges.tolist(), "expected": expected.tolist()}
    return reference


def parse_args(argv=None):
    """Parse argumen CLI."""
    parser = argparse.ArgumentParser(description="Buat serving/reference.json.")
    parser.add_argument("--data", default=str(ROOT / "data" / "processed" / "features.parquet"))
    parser.add_argument("--out", default=str(ROOT / "serving" / "reference.json"))
    parser.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    return parser.parse_args(argv)


def main(argv=None):
    """Entry point. Mengembalikan exit code (0 = sukses, 1 = gagal)."""
    args = parse_args(argv)
    try:
        df = pd.read_parquet(args.data)
        classes = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))["model"]["classes"]
        missing = [f for f in MONITORED_FEATURES if f not in df.columns]
        if missing:
            raise ValueError(f"Fitur tidak ada pada data: {missing}")
        reference = build_reference(df, MONITORED_FEATURES, classes)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Gagal: {exc}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(reference, indent=1), encoding="utf-8")
    print(f"Referensi disimpan: {args.out} ({reference['rows']} baris, "
          f"{len(reference['features'])} fitur)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
