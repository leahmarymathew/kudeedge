# KubeEdge ML Inference Pipeline

A KubeEdge-based ML inference pipeline that dynamically deploys ONNX Runtime inference services to edge nodes using Kubernetes Deployments, Services, ConfigMaps, and RBAC. Implements edge-local prediction serving and cloud-to-edge workload routing using NodePort-based communication, eliminating cloud-side inference dependencies.

## Architecture

```
Cloud Node
├── KubeEdge CloudCore  (kubeedge/setup-cloud.sh)
└── cloud-scheduler (Pod)
      │  1. watches node labels (node-role.kubernetes.io/edge='')
      │  2. creates Deployment + NodePort Service per edge node
      │  3. routes POST /predict via http://<InternalIP>:<NodePort>
      ▼
Edge Node(s)
├── KubeEdge EdgeCore   (kubeedge/setup-edge.sh)
└── edge-inference-server (Pod)
      └── onnxruntime  ←  iris_classifier.onnx (baked into image)
```

Client sends `POST /predict` to the cloud scheduler → scheduler round-robins across registered edge nodes using each node's `InternalIP` and `NodePort` → inference runs fully locally on the edge node → result (label + probabilities + node ID) returned to client.

**Networking note:** KubeEdge does not run `kube-proxy` on edge nodes, so ClusterIP service DNS (`svc.cluster.local`) is not routable from cloud pods to edge pods without EdgeMesh. This project avoids that dependency by routing directly to each edge node's `InternalIP` on the auto-assigned `NodePort`.

## Project layout

```
├── inference-server/           # Edge-side ONNX inference server
│   ├── server.py               # FastAPI: /predict /health /model-info
│   ├── generate_model.py       # Trains iris-classifier, exports to ONNX
│   ├── requirements-build.txt  # Build-stage deps: scikit-learn, skl2onnx, onnx
│   ├── requirements-runtime.txt# Runtime deps: fastapi, onnxruntime, uvicorn
│   ├── requirements.txt        # Alias for requirements-runtime.txt (local dev)
│   ├── .dockerignore
│   └── Dockerfile              # Multi-stage: model generation + slim runtime
├── cloud-scheduler/            # Cloud-side workload scheduler
│   ├── scheduler.py            # FastAPI + k8s watcher + NodePort routing
│   ├── requirements.txt
│   ├── .dockerignore
│   └── Dockerfile
├── k8s/
│   ├── namespace.yaml
│   ├── rbac.yaml               # ServiceAccount + ClusterRole for the scheduler
│   ├── configmap.yaml          # Model config injected into pods via envFrom
│   ├── edge-inference-deployment.yaml   # nodeSelector + NoSchedule toleration
│   ├── edge-inference-service.yaml      # NodePort service
│   ├── cloud-scheduler-deployment.yaml  # Pinned to control-plane node
│   └── cloud-scheduler-service.yaml     # ClusterIP (cloud-internal only)
├── kubeedge/                   # KubeEdge cluster setup
│   ├── cloudcore.yaml          # CloudCore reference config (annotated placeholders)
│   ├── edgecore.yaml           # EdgeCore reference config (annotated placeholders)
│   ├── setup-cloud.sh          # Install keadm + init CloudCore on the cloud node
│   └── setup-edge.sh           # Install keadm + join edge node to the cluster
└── scripts/
    ├── build.sh                # docker build (+ optional registry push)
    ├── deploy.sh               # kubectl apply in dependency order
    └── test_inference.py       # End-to-end validation against 5 iris samples
```

## Prerequisites

- Two machines (or VMs): one cloud/control-plane node, one or more edge nodes
- Kubernetes ≥ 1.20 running on the cloud node with `kubectl` configured
- KubeEdge ≥ 1.17 — use the setup scripts in `kubeedge/` if starting from scratch
- Docker (or compatible builder) on the machine running `build.sh`
- Network connectivity from the cloud node to each edge node's IP

## Quickstart

### Step 1 — Set up the KubeEdge cluster

**On the cloud node:**

```bash
CLOUD_NODE_IP=<your-cloud-ip> bash kubeedge/setup-cloud.sh
# Copy the printed join token
```

**On each edge node:**

```bash
CLOUD_NODE_IP=<your-cloud-ip> TOKEN=<token> bash kubeedge/setup-edge.sh
```

Verify both nodes are visible:

```bash
kubectl get nodes
# NAME         STATUS   ROLES           AGE
# master       Ready    control-plane   Xm
# edge-node-1  Ready    edge            Xm
```

If you already have a running KubeEdge cluster, skip this step.

### Step 2 — Build images

```bash
# Local build (no registry push)
bash scripts/build.sh

# Build and push to a registry
REGISTRY=registry.example.com TAG=v1.0 bash scripts/build.sh
```

The `edge-inference` image uses a two-stage build: the `model-builder` stage installs scikit-learn and skl2onnx, trains the iris classifier, and converts it to ONNX. The runtime stage installs only onnxruntime, fastapi, and uvicorn — the model binary is copied across from the builder stage. The result is a lean image with no ML training dependencies.

### Step 3 — Deploy

```bash
bash scripts/deploy.sh
```

This applies manifests in order: namespace → RBAC → ConfigMap → cloud scheduler. The scheduler then watches for edge nodes and automatically creates a `Deployment` and `NodePort` `Service` for each one.

To manually deploy the inference server on a known edge node:

```bash
kubectl apply -f k8s/edge-inference-deployment.yaml
kubectl apply -f k8s/edge-inference-service.yaml
```

### Step 4 — Test

```bash
# Via the cloud scheduler (routes to an edge node internally)
python scripts/test_inference.py --url http://<cloud-scheduler-ip>:8000

# Directly against an edge inference server
python scripts/test_inference.py --url http://<edge-node-ip>:<nodeport> --direct
```

Expected output:

```
[PASS] sample=0  expected=setosa      got=setosa      node=edge-node-1  latency=4.2ms
[PASS] sample=1  expected=virginica   got=virginica   node=edge-node-1  latency=3.8ms
[PASS] sample=2  expected=versicolor  got=versicolor  node=edge-node-1  latency=3.5ms
[PASS] sample=3  expected=setosa      got=setosa      node=edge-node-1  latency=3.9ms
[PASS] sample=4  expected=virginica   got=virginica   node=edge-node-1  latency=3.7ms

Result: 5/5 passed
```

## API reference

### Cloud scheduler (`cloud-scheduler`, port 8000)

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/predict` | Route prediction to an edge node |
| `GET` | `/nodes` | List registered edge nodes (includes IP, NodePort, status) |
| `GET` | `/health` | Scheduler health + active node count |

`POST /predict` body:

```json
{
  "features": [5.1, 3.5, 1.4, 0.2],
  "request_id": "optional-trace-id",
  "target_node": "optional-edge-node-name"
}
```

### Edge inference server (`edge-inference`, port 8080)

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/predict` | Run ONNX inference |
| `GET` | `/health` | Server health + model load status |
| `GET` | `/model-info` | Model name, class labels, input/output shapes |

## Configuration

All runtime configuration is stored in `k8s/configmap.yaml` and injected into pods via `envFrom`. Key fields:

| Key | Default | Description |
|-----|---------|-------------|
| `MODEL_NAME` | `iris-classifier` | Model identifier returned in responses |
| `MODEL_PATH` | `/models/iris_classifier.onnx` | Path to ONNX file inside the container |
| `CLASS_LABELS` | `setosa,versicolor,virginica` | Comma-separated output labels |
| `SERVER_PORT` | `8080` | Inference server listen port |

## How scheduling works

The cloud scheduler runs a background thread that streams Kubernetes node watch events filtered by `node-role.kubernetes.io/edge=''`. When an edge node is detected:

1. A `Deployment` named `inference-<node-name>` is created, pinned to that node via `spec.nodeName` with a toleration for the `NoSchedule` edge taint.
2. A `NodePort` `Service` named `inference-svc-<node-name>` is created. The assigned port is read back from the Kubernetes API.
3. The node's `InternalIP` is read from `node.status.addresses`.
4. The node is registered in the routing table as `http://<InternalIP>:<NodePort>`.

Prediction requests are round-robined across all registered nodes unless `target_node` is specified. When a node is deleted, it is removed from the routing table.

## KubeEdge setup files

`kubeedge/cloudcore.yaml` and `kubeedge/edgecore.yaml` are annotated reference configurations for KubeEdge v1.17. All placeholder values (`CLOUD_NODE_IP`, `EDGE_NODE_IP`, `EDGE_NODE_HOSTNAME`, `TOKEN`) are uppercase and documented inline.

The setup scripts (`setup-cloud.sh`, `setup-edge.sh`) detect CPU architecture automatically (`amd64` / `arm64`) and work on x86 VMs as well as ARM edge devices (Raspberry Pi, Jetson Nano).

## Replacing the model

1. Update `inference-server/generate_model.py` with your training code and `convert_sklearn` / `torch.onnx.export` call.
2. Update `inference-server/requirements-build.txt` with any additional training dependencies.
3. Update `k8s/configmap.yaml` (`MODEL_NAME`, `CLASS_LABELS`, `INPUT_SHAPE`) to match the new model.
4. Rebuild and redeploy: `bash scripts/build.sh && bash scripts/deploy.sh`.
