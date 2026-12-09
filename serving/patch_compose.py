import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "docker-compose.yaml"
SNIPPET = ROOT / "serving" / "compose-snippet.yaml"


def main():
    """Sisipkan snippet sebelum blok `networks:` tingkat atas."""
    text = COMPOSE.read_text(encoding="utf-8")
    if re.search(r"^  model-serve:", text, re.M):
        print("Layanan model-serve sudah ada di docker-compose.yaml. Tidak ada perubahan.")
        return 0
    top_level_networks = re.search(r"^networks:\s*$", text, re.M)
    if not top_level_networks:
        print("Blok 'networks:' tingkat atas tidak ditemukan.", file=sys.stderr)
        return 1
    snippet = SNIPPET.read_text(encoding="utf-8").rstrip() + "\n\n"
    COMPOSE.write_text(text[:top_level_networks.start()] + snippet
                       + text[top_level_networks.start():], encoding="utf-8")
    print("Disisipkan: model-serve (replicas: 3) dan gateway.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
