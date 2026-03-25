"""
End-to-end inference test.

Usage:
    # Against the cloud scheduler (routes to an edge node internally):
    python scripts/test_inference.py --url http://localhost:8000

    # Directly against an edge inference server:
    python scripts/test_inference.py --url http://<edge-node-ip>:<nodeport> --direct
"""
import argparse
import json
import sys
import time
import urllib.request
import urllib.error

IRIS_SAMPLES = [
    # [sepal_length, sepal_width, petal_length, petal_width]  expected_label
    ([5.1, 3.5, 1.4, 0.2], "setosa"),
    ([6.7, 3.0, 5.2, 2.3], "virginica"),
    ([5.9, 3.0, 4.2, 1.5], "versicolor"),
    ([4.6, 3.1, 1.5, 0.2], "setosa"),
    ([7.7, 2.6, 6.9, 2.3], "virginica"),
]


def post(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL")
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Talk directly to an inference server (not the scheduler)",
    )
    args = parser.parse_args()

    base = args.url.rstrip("/")
    predict_url = f"{base}/predict"
    health_url = f"{base}/health"

    print(f"Target: {base}\n")

    # Health check
    try:
        h = get(health_url)
        print(f"Health: {json.dumps(h, indent=2)}\n")
    except urllib.error.URLError as exc:
        print(f"ERROR: cannot reach {health_url}: {exc}", file=sys.stderr)
        sys.exit(1)

    # List edge nodes (scheduler only)
    if not args.direct:
        try:
            nodes = get(f"{base}/nodes")
            print(f"Active edge nodes: {json.dumps(nodes, indent=2)}\n")
        except urllib.error.URLError:
            pass

    # Run predictions
    passed = 0
    for i, (features, expected) in enumerate(IRIS_SAMPLES):
        payload = {"features": features, "request_id": f"test-{i}"}
        t0 = time.perf_counter()
        result = post(predict_url, payload)
        latency_ms = (time.perf_counter() - t0) * 1000

        ok = result.get("label") == expected
        passed += ok
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] sample={i}  expected={expected}  got={result.get('label')}  "
            f"node={result.get('node_id', 'n/a')}  latency={latency_ms:.1f}ms"
        )

    print(f"\nResult: {passed}/{len(IRIS_SAMPLES)} passed")
    sys.exit(0 if passed == len(IRIS_SAMPLES) else 1)


if __name__ == "__main__":
    main()
