# --- build stage: train model and export to ONNX ---
FROM python:3.11-slim AS model-builder

WORKDIR /build
COPY requirements-build.txt .
RUN pip install --no-cache-dir -r requirements-build.txt

COPY generate_model.py .
RUN python generate_model.py

# --- runtime stage: lean inference server ---
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt

COPY --from=model-builder /models /models
COPY server.py .

EXPOSE 8080

ENV MODEL_PATH=/models/iris_classifier.onnx \
    MODEL_NAME=iris-classifier \
    CLASS_LABELS=setosa,versicolor,virginica \
    SERVER_PORT=8080

CMD ["python", "server.py"]
