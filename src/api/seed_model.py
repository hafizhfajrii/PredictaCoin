"""
Menyiapkan model awal pada MLflow server untuk Docker Compose (LK-09).

Bila alias `production` belum ada pada Model Registry, skrip ini melatih model
(hyperparameter dari config.yaml), mendaftarkannya, lalu memberinya stage
Production. Bila model sudah ada (mis. setelah `docker compose down` tanpa -v,
karena data tersimpan di volume), pelatihan dilewati.

Jalankan (di dalam kontainer):
    python src/api/seed_model.py            # lewati bila model sudah ada
    python src/api/seed_model.py --force    # latih dan daftarkan versi baru
"""

import argparse
import logging
import sys
import time
import urllib.request
from datetime import datetime

import mlflow
import registry_tool
import train
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

logger = logging.getLogger("seed_model")


def wait_for_server(tracking_uri, timeout=60):
    """Tunggu hingga endpoint /health tracking server menjawab."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"{tracking_uri.rstrip('/')}/health", timeout=3)
            return True
        except OSError:
            time.sleep(2)
    return False


def model_exists(client, name, alias):
    """True bila registry sudah memiliki model dengan alias tersebut."""
    try:
        client.get_model_version_by_alias(name, alias)
        return True
    except MlflowException:
        return False


def parse_args(argv=None):
    """Parse argumen CLI."""
    parser = argparse.ArgumentParser(description="Seed model awal ke MLflow server.")
    parser.add_argument("--name", default=registry_tool.DEFAULT_MODEL_NAME)
    parser.add_argument("--alias", default="production")
    parser.add_argument("--data", default="data/processed/features.parquet")
    parser.add_argument("--tracking-uri", default=train.default_tracking_uri())
    parser.add_argument("--force", action="store_true",
                        help="latih dan daftarkan versi baru walau model sudah ada")
    return parser.parse_args(argv)


def main(argv=None):
    """Entry point. Mengembalikan exit code (0 = sukses, 1 = gagal)."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")
    if not wait_for_server(args.tracking_uri):
        logger.error("Tracking server %s tidak merespons.", args.tracking_uri)
        return 1

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    if not args.force and model_exists(client, args.name, args.alias):
        logger.info("Model '%s' (alias %s) sudah ada di registry. Pelatihan dilewati.",
                    args.name, args.alias)
        return 0

    # Experiment dibuat tanpa artifact_location agar artefak dikelola server.
    if client.get_experiment_by_name(train.DEFAULT_EXPERIMENT) is None:
        client.create_experiment(train.DEFAULT_EXPERIMENT)

    run_name = f"compose-seed-{datetime.now():%Y%m%d%H%M%S}"
    code = train.main(["--from-config", "--data", args.data,
                       "--data-version", "compose-seed", "--run-name", run_name,
                       "--tracking-uri", args.tracking_uri])
    if code != 0:
        return code
    return registry_tool.main(["register", "--name", args.name,
                               "--run-name", run_name, "--stage", "Production",
                               "--tracking-uri", args.tracking_uri])


if __name__ == "__main__":
    sys.exit(main())
