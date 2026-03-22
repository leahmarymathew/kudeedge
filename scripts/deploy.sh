#!/usr/bin/env bash
# Applies all Kubernetes manifests in dependency order.
set -euo pipefail

KUBECTL=${KUBECTL:-kubectl}

echo "==> Creating namespace"
$KUBECTL apply -f k8s/namespace.yaml

echo "==> Applying RBAC"
$KUBECTL apply -f k8s/rbac.yaml

echo "==> Applying ConfigMap"
$KUBECTL apply -f k8s/configmap.yaml

echo "==> Deploying cloud scheduler (cloud node)"
$KUBECTL apply -f k8s/cloud-scheduler-deployment.yaml
$KUBECTL apply -f k8s/cloud-scheduler-service.yaml

echo "==> Waiting for scheduler to be ready"
$KUBECTL rollout status deployment/cloud-scheduler \
    -n kubeedge-inference --timeout=120s

echo ""
echo "The scheduler watches for edge nodes labelled node-role.kubernetes.io/edge='' and"
echo "auto-creates Deployments + Services on them.  To manually deploy the inference"
echo "server to a known edge node:"
echo ""
echo "  kubectl apply -f k8s/edge-inference-deployment.yaml"
echo "  kubectl apply -f k8s/edge-inference-service.yaml"
echo ""
echo "==> Done"
