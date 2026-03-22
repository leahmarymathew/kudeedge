#!/usr/bin/env bash
set -euo pipefail

REGISTRY=${REGISTRY:-""}
TAG=${TAG:-"latest"}

inference_img="${REGISTRY:+$REGISTRY/}edge-inference:$TAG"
scheduler_img="${REGISTRY:+$REGISTRY/}cloud-scheduler:$TAG"

echo "==> Building inference server image: $inference_img"
docker build -t "$inference_img" inference-server/

echo "==> Building cloud scheduler image: $scheduler_img"
docker build -t "$scheduler_img" cloud-scheduler/

if [[ -n "$REGISTRY" ]]; then
    echo "==> Pushing images to $REGISTRY"
    docker push "$inference_img"
    docker push "$scheduler_img"
fi

echo "==> Done"
