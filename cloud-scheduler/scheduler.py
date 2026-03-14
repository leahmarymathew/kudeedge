"""
Cloud-side ML workload scheduler for KubeEdge.

Responsibilities:
  - Watch for edge nodes (label node-role.kubernetes.io/edge='')
  - Auto-create an inference Deployment + NodePort Service on each edge node
  - Route /predict requests to edge nodes via <InternalIP>:<NodePort>

Networking note:
  KubeEdge does not run kube-proxy on edge nodes, so ClusterIP services are not
  routable from cloud pods to edge pods without EdgeMesh. This scheduler avoids
  that issue by building URLs from the edge node's InternalIP and the auto-assigned
  NodePort, which works over the direct cloud-to-edge network path.
"""
import logging
import os
import threading
import time
from typing import Dict, List, Optional

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from kubernetes import client, config, watch
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

NAMESPACE = os.getenv("NAMESPACE", "kubeedge-inference")
EDGE_LABEL_KEY = os.getenv("EDGE_LABEL_KEY", "node-role.kubernetes.io/edge")
INFERENCE_IMAGE = os.getenv("INFERENCE_IMAGE", "edge-inference:latest")
INFERENCE_PORT = int(os.getenv("INFERENCE_PORT", "8080"))
CONFIGMAP_NAME = os.getenv("CONFIGMAP_NAME", "onnx-model-config")
SCHEDULER_PORT = int(os.getenv("SCHEDULER_PORT", "8000"))

app = FastAPI(title="KubeEdge ML Workload Scheduler", version="1.0.0")

# node_name → {"url": str, "ip": str, "nodeport": int, "status": str}
_edge_nodes: Dict[str, Dict] = {}
_rr_lock = threading.Lock()
_rr_idx = 0
_k8s_core: Optional[client.CoreV1Api] = None
_k8s_apps: Optional[client.AppsV1Api] = None


# ---------------------------------------------------------------------------
# Kubernetes helpers
# ---------------------------------------------------------------------------

def _init_k8s() -> None:
    global _k8s_core, _k8s_apps
    try:
        config.load_incluster_config()
        log.info("k8s: in-cluster config")
    except config.ConfigException:
        config.load_kube_config()
        log.info("k8s: local kubeconfig")
    _k8s_core = client.CoreV1Api()
    _k8s_apps = client.AppsV1Api()


def _get_node_internal_ip(node_obj: client.V1Node) -> Optional[str]:
    for addr in node_obj.status.addresses:
        if addr.type == "InternalIP":
            return addr.address
    return None


def _ensure_deployment(node_name: str) -> None:
    name = f"inference-{node_name}"
    body = client.V1Deployment(
        metadata=client.V1ObjectMeta(
            name=name,
            namespace=NAMESPACE,
            labels={"app": "edge-inference", "edge-node": node_name},
        ),
        spec=client.V1DeploymentSpec(
            replicas=1,
            selector=client.V1LabelSelector(
                match_labels={"app": "edge-inference", "edge-node": node_name}
            ),
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(
                    labels={"app": "edge-inference", "edge-node": node_name}
                ),
                spec=client.V1PodSpec(
                    node_name=node_name,
                    tolerations=[
                        client.V1Toleration(
                            key="node-role.kubernetes.io/edge",
                            operator="Exists",
                            effect="NoSchedule",
                        )
                    ],
                    containers=[
                        client.V1Container(
                            name="inference-server",
                            image=INFERENCE_IMAGE,
                            image_pull_policy="IfNotPresent",
                            ports=[client.V1ContainerPort(container_port=INFERENCE_PORT)],
                            env=[
                                client.V1EnvVar(
                                    name="NODE_NAME",
                                    value_from=client.V1EnvVarSource(
                                        field_ref=client.V1ObjectFieldSelector(
                                            field_path="spec.nodeName"
                                        )
                                    ),
                                )
                            ],
                            env_from=[
                                client.V1EnvFromSource(
                                    config_map_ref=client.V1ConfigMapEnvSource(
                                        name=CONFIGMAP_NAME
                                    )
                                )
                            ],
                            resources=client.V1ResourceRequirements(
                                requests={"cpu": "100m", "memory": "128Mi"},
                                limits={"cpu": "500m", "memory": "512Mi"},
                            ),
                            liveness_probe=client.V1Probe(
                                http_get=client.V1HTTPGetAction(
                                    path="/health", port=INFERENCE_PORT
                                ),
                                initial_delay_seconds=15,
                                period_seconds=20,
                            ),
                            readiness_probe=client.V1Probe(
                                http_get=client.V1HTTPGetAction(
                                    path="/health", port=INFERENCE_PORT
                                ),
                                initial_delay_seconds=10,
                                period_seconds=10,
                            ),
                        )
                    ],
                ),
            ),
        ),
    )
    try:
        _k8s_apps.create_namespaced_deployment(namespace=NAMESPACE, body=body)
        log.info("Created Deployment %s", name)
    except client.rest.ApiException as exc:
        if exc.status == 409:
            log.debug("Deployment %s already exists", name)
        else:
            log.error("Failed to create Deployment %s: %s", name, exc)


def _ensure_service(node_name: str) -> Optional[int]:
    """Create a NodePort Service for the edge inference pod and return the assigned nodePort."""
    name = f"inference-svc-{node_name}"
    body = client.V1Service(
        metadata=client.V1ObjectMeta(
            name=name,
            namespace=NAMESPACE,
            labels={"app": "edge-inference", "edge-node": node_name},
        ),
        spec=client.V1ServiceSpec(
            selector={"app": "edge-inference", "edge-node": node_name},
            ports=[
                client.V1ServicePort(
                    port=INFERENCE_PORT, target_port=INFERENCE_PORT, protocol="TCP"
                )
            ],
            type="NodePort",
        ),
    )
    try:
        svc = _k8s_core.create_namespaced_service(namespace=NAMESPACE, body=body)
        nodeport = svc.spec.ports[0].node_port
        log.info("Created Service %s (NodePort %d)", name, nodeport)
        return nodeport
    except client.rest.ApiException as exc:
        if exc.status == 409:
            svc = _k8s_core.read_namespaced_service(name=name, namespace=NAMESPACE)
            nodeport = svc.spec.ports[0].node_port
            log.debug("Service %s already exists (NodePort %d)", name, nodeport)
            return nodeport
        log.error("Failed to create Service %s: %s", name, exc)
        return None


def _register_node(node_obj: client.V1Node) -> None:
    node_name = node_obj.metadata.name
    node_ip = _get_node_internal_ip(node_obj)
    if not node_ip:
        log.warning("No InternalIP for node %s — skipping registration", node_name)
        return

    _ensure_deployment(node_name)
    nodeport = _ensure_service(node_name)
    if nodeport is None:
        log.error("Could not resolve NodePort for %s — skipping", node_name)
        return

    url = f"http://{node_ip}:{nodeport}"
    _edge_nodes[node_name] = {
        "url": url,
        "ip": node_ip,
        "nodeport": nodeport,
        "status": "active",
    }
    log.info("Edge node registered: %s → %s", node_name, url)


def _deregister_node(node_name: str) -> None:
    _edge_nodes.pop(node_name, None)
    log.info("Edge node removed: %s", node_name)


# ---------------------------------------------------------------------------
# Background watcher (blocking kubernetes watch in a daemon thread)
# ---------------------------------------------------------------------------

def _watch_thread() -> None:
    w = watch.Watch()
    label_selector = f"{EDGE_LABEL_KEY}="
    retry_delay = 5
    while True:
        try:
            for event in w.stream(
                _k8s_core.list_node,
                label_selector=label_selector,
                timeout_seconds=120,
            ):
                node_obj: client.V1Node = event["object"]
                node_name: str = node_obj.metadata.name
                etype: str = event["type"]
                if etype in ("ADDED", "MODIFIED"):
                    if node_name not in _edge_nodes:
                        _register_node(node_obj)
                elif etype == "DELETED":
                    _deregister_node(node_name)
            retry_delay = 5  # reset backoff on clean stream end
        except Exception as exc:
            log.error("Watch stream error: %s — retrying in %ds", exc, retry_delay)
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 60)  # exponential backoff, cap 60s


# ---------------------------------------------------------------------------
# FastAPI lifecycle + endpoints
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def _startup() -> None:
    _init_k8s()

    existing = _k8s_core.list_node(label_selector=f"{EDGE_LABEL_KEY}=")
    for node in existing.items:
        _register_node(node)
    log.info("Scheduler ready | edge nodes found: %d", len(_edge_nodes))

    threading.Thread(target=_watch_thread, daemon=True, name="node-watcher").start()


class PredictRequest(BaseModel):
    features: List[float]
    request_id: Optional[str] = None
    target_node: Optional[str] = None  # pin to a specific edge node


@app.post("/predict")
async def predict(req: PredictRequest) -> dict:
    global _rr_idx
    if not _edge_nodes:
        raise HTTPException(503, "No edge nodes available")

    if req.target_node:
        if req.target_node not in _edge_nodes:
            raise HTTPException(404, f"Edge node '{req.target_node}' not registered")
        target = _edge_nodes[req.target_node]
    else:
        with _rr_lock:
            nodes = list(_edge_nodes.values())
            target = nodes[_rr_idx % len(nodes)]
            _rr_idx += 1

    async with httpx.AsyncClient(timeout=10.0) as http:
        try:
            resp = await http.post(
                f"{target['url']}/predict",
                json=req.model_dump(),
            )
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(502, f"Edge inference error: {exc}") from exc
        except httpx.RequestError as exc:
            raise HTTPException(504, f"Edge node unreachable: {exc}") from exc


@app.get("/nodes")
async def list_nodes() -> dict:
    return {"edge_nodes": _edge_nodes, "count": len(_edge_nodes)}


@app.get("/health")
async def health() -> dict:
    return {"status": "healthy", "active_edge_nodes": len(_edge_nodes)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=SCHEDULER_PORT)
