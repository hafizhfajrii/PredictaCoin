set -euo pipefail

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"
MODEL_URI="${MODEL_URI:-models:/predictacoin-trend-xgb@production}"
IMAGE="${IMAGE:-predictacoin-model-serve:latest}"

echo "Tracking server : $MLFLOW_TRACKING_URI"
echo "Model           : $MODEL_URI"
echo "Image           : $IMAGE"

mlflow models build-docker -m "$MODEL_URI" -n "$IMAGE" --env-manager local

echo "Selesai. Cek dengan: docker images | grep predictacoin-model-serve"
