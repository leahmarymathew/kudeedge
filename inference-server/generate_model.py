"""Generates an iris-classifier ONNX model and saves it to /models/."""
import os
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


def generate(output_path: str = "/models/iris_classifier.onnx") -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    iris = load_iris()
    X, y = iris.data.astype(np.float32), iris.target

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=200, random_state=42)),
    ])
    pipeline.fit(X, y)

    initial_type = [("float_input", FloatTensorType([None, 4]))]
    onnx_model = convert_sklearn(pipeline, initial_types=initial_type, target_opset=12)

    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    print(f"Model saved → {output_path}")
    return output_path


if __name__ == "__main__":
    generate()
