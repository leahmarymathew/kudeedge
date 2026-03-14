FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scheduler.py .

EXPOSE 8000

ENV NAMESPACE=kubeedge-inference \
    EDGE_LABEL_KEY=node-role.kubernetes.io/edge \
    INFERENCE_IMAGE=edge-inference:latest \
    INFERENCE_PORT=8080 \
    CONFIGMAP_NAME=onnx-model-config \
    SCHEDULER_PORT=8000

CMD ["python", "scheduler.py"]
