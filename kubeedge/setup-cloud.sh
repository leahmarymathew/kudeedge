#!/usr/bin/env bash
# Installs keadm and starts KubeEdge CloudCore on the cloud/control-plane node.
# Run this AFTER kubectl is configured and your Kubernetes cluster is up.
#
# Usage:
#   CLOUD_NODE_IP=192.168.1.10 bash setup-cloud.sh
set -euo pipefail

KUBEEDGE_VERSION=${KUBEEDGE_VERSION:-"1.17.0"}
CLOUD_NODE_IP=${CLOUD_NODE_IP:-""}

if [[ -z "$CLOUD_NODE_IP" ]]; then
    echo "ERROR: Set CLOUD_NODE_IP to this machine's IP before running."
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

echo "==> Initializing CloudCore (advertise-address=$CLOUD_NODE_IP)"
keadm init \
    --advertise-address="$CLOUD_NODE_IP" \
    --kubeedge-version="$KUBEEDGE_VERSION"

echo ""
echo "==> CloudCore is running."
echo ""
echo "Join token for edge nodes:"
echo ""
keadm gettoken
echo ""
echo "Copy that token, set it as TOKEN= on each edge machine, then run setup-edge.sh."
echo ""
echo "Verify the node appears after joining:"
echo "  kubectl get nodes"
