#!/usr/bin/env bash
# Installs keadm and joins this machine to the KubeEdge cluster as an edge node.
# Run this on the edge device AFTER setup-cloud.sh has completed on the cloud node.
#
# Usage:
#   CLOUD_NODE_IP=192.168.1.10 TOKEN=<token-from-keadm-gettoken> bash setup-edge.sh
set -euo pipefail

KUBEEDGE_VERSION=${KUBEEDGE_VERSION:-"1.17.0"}
CLOUD_NODE_IP=${CLOUD_NODE_IP:-""}
TOKEN=${TOKEN:-""}

if [[ -z "$CLOUD_NODE_IP" || -z "$TOKEN" ]]; then
    echo "ERROR: Set CLOUD_NODE_IP and TOKEN before running."
    echo "  Get TOKEN from the cloud node: keadm gettoken"
    exit 1
fi

ARCH=$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')
TMP=$(mktemp -d)

echo "==> Downloading keadm v${KUBEEDGE_VERSION} (${ARCH})"
wget -qO "$TMP/keadm.tar.gz" \
    "https://github.com/kubeedge/kubeedge/releases/download/v${KUBEEDGE_VERSION}/keadm-v${KUBEEDGE_VERSION}-linux-${ARCH}.tar.gz"
tar -xzf "$TMP/keadm.tar.gz" -C "$TMP"
install -m 0755 "$TMP/keadm-v${KUBEEDGE_VERSION}-linux-${ARCH}/keadm" /usr/local/bin/keadm
rm -rf "$TMP"

echo "==> keadm $(keadm version)"

echo "==> Joining cluster via CloudCore at ${CLOUD_NODE_IP}:10000"
keadm join \
    --cloudcore-ipport="${CLOUD_NODE_IP}:10000" \
    --token="$TOKEN" \
    --kubeedge-version="$KUBEEDGE_VERSION"

echo ""
echo "==> Edge node joined successfully."
echo ""
echo "Verify on the cloud node:"
echo "  kubectl get nodes"
echo ""
echo "Expected output:"
echo "  NAME         STATUS   ROLES           AGE"
echo "  master       Ready    control-plane   Xm"
echo "  edge-node-1  Ready    edge            Xm"
echo ""
echo "Then deploy the inference pipeline:"
echo "  cd .. && bash scripts/deploy.sh"
