"""
Menambahkan observabilitas LK-11 ke docker-compose.yaml:
  1. mengganti layanan model-serve (LK-10) dengan versi ber-/metrics,
  2. menyisipkan layanan prometheus dan grafana,
  3. menambah volume prometheus-data dan grafana-data.
Layanan LK-09 dan gateway LK-10 tidak diubah.

Jalankan dari root proyek:
    python monitoring/patch_compose.py
Aman dijalankan ulang: bila prometheus sudah ada, tidak ada yang diubah.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.yaml"
MODEL_SERVE = ROOT / "monitoring" / "compose-model-serve.yaml"
MONITORING = ROOT / "monitoring" / "compose-monitoring.yaml"


def replace_model_serve(text, block):
    """Ganti blok layanan model-serve (dari `model-serve:` sampai sebelum komentar gateway)."""
    start = re.search(r"^  model-serve:\s*$", text, re.M)
    gateway = re.search(r"^  gateway:\s*$", text, re.M)
    if not start or not gateway or gateway.start() < start.start():
        raise ValueError("Blok model-serve dan gateway (LK-10) tidak ditemukan.")
    comments = re.search(r"(?:^  #.*\n|^\n)+(?=^  gateway:)", text[start.start():], re.M)
    end = start.start() + comments.start() if comments else gateway.start()
    return text[:start.start()] + block.rstrip() + "\n\n" + text[end:]


def main():
    """Terapkan perubahan ke docker-compose.yaml."""
    text = COMPOSE.read_text(encoding="utf-8")
    if re.search(r"^  prometheus:", text, re.M):
        print("Layanan prometheus sudah ada di docker-compose.yaml. Tidak ada perubahan.")
        return 0
    try:
        text = replace_model_serve(text, MODEL_SERVE.read_text(encoding="utf-8"))
    except ValueError as exc:
        print(f"Gagal: {exc}", file=sys.stderr)
        return 1

    networks = re.search(r"^networks:\s*$", text, re.M)
    volumes = re.search(r"^volumes:\s*$", text, re.M)
    if not networks or not volumes:
        print("Blok 'networks:' atau 'volumes:' tingkat atas tidak ditemukan.", file=sys.stderr)
        return 1
    monitoring = MONITORING.read_text(encoding="utf-8").rstrip() + "\n\n"
    text = text[:networks.start()] + monitoring + text[networks.start():]
    volumes = re.search(r"^volumes:\s*$", text, re.M)
    text = (text[:volumes.end()] + "\n  prometheus-data:\n  grafana-data:"
            + text[volumes.end():])
    COMPOSE.write_text(text, encoding="utf-8")
    print("Diperbarui: model-serve (ber-/metrics), prometheus, grafana, dan volume.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
