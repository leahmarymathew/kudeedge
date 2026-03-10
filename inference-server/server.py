"""Edge-side ONNX inference server — runs on the KubeEdge edge node."""
import os
import logging
from typing import List, Optional

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "/models/iris_classifier.onnx")
MODEL_NAME = os.getenv("MODEL_NAME", "iris-classifier")
CLASS_LABELS = os.getenv("CLASS_LABELS", "setosa,versicolor,virginica").split(",")
SERVER_PORT = int(os.getenv("SERVER_PORT", "8080"))
NODE_NAME = os.getenv("NODE_NAME", "unknown-edge-node")

app = FastAPI(title="Edge ONNX Inference Server", version="1.0.0")
_session: Optional[ort.InferenceSession] = None


@app.on_event("startup")
async def _load_model() -> None:
    global _session
    log.info("Loading ONNX model from %s", MODEL_PATH)
    _session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    inp = [i.name for i in _session.get_inputs()]
    out = [o.name for o in _session.get_outputs()]
    log.info("Model ready | inputs=%s outputs=%s", inp, out)


class PredictRequest(BaseModel):
    features: List[float]
    request_id: Optional[str] = None


class PredictResponse(BaseModel):
    prediction: int
    label: str
    probabilities: List[float]
    model_name: str
    node_id: str
    request_id: Optional[str]


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest) -> PredictResponse:
    if _session is None:
        raise HTTPException(503, "Model not loaded")

    try:
        x = np.array([req.features], dtype=np.float32)
        input_name = _session.get_inputs()[0].name
        outputs = _session.run(None, {input_name: x})
    except Exception as exc:
        log.exception("Inference error")
        raise HTTPException(500, str(exc)) from exc

    prediction = int(outputs[0][0])
    label = CLASS_LABELS[prediction] if prediction < len(CLASS_LABELS) else str(prediction)

    probabilities: List[float] = []
    if len(outputs) > 1:
        raw = outputs[1]
        if isinstance(raw[0], dict):
            probabilities = [float(raw[0].get(i, 0.0)) for i in range(len(CLASS_LABELS))]
        else:
            probabilities = [float(p) for p in raw[0]]

    return PredictResponse(
        prediction=prediction,
        label=label,
        probabilities=probabilities,
        model_name=MODEL_NAME,
        node_id=NODE_NAME,
        request_id=req.request_id,
    )


@app.get("/health")
async def health() -> dict:
    return {
        "status": "healthy" if _session is not None else "model-not-loaded",
        "model": MODEL_NAME,
        "node_id": NODE_NAME,
    }


@app.get("/model-info")
async def model_info() -> dict:
    if _session is None:
        raise HTTPException(503, "Model not loaded")
    return {
        "model_name": MODEL_NAME,
        "model_path": MODEL_PATH,
        "class_labels": CLASS_LABELS,
        "inputs": [
            {"name": i.name, "shape": i.shape, "type": i.type}
            for i in _session.get_inputs()
        ],
        "outputs": [
            {"name": o.name, "shape": o.shape, "type": o.type}
            for o in _session.get_outputs()
        ],
        "node_id": NODE_NAME,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=SERVER_PORT)
