"""Check a RUNNING API from the outside: the model is loaded and a real prediction is right.

It only uses the standard library, so it works against a local container or a deployed service.

Usage:
    python scripts/smoke_test.py [http://127.0.0.1:8080]
"""

import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = 31
WAIT_SECONDS = 60


def call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as r:
        return json.load(r)


def wait_until_ready(base):
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        try:
            return call(f"{base}/health")
        except (urllib.error.URLError, OSError):
            if time.monotonic() > deadline:
                sys.exit(f"FAILED: {base} did not answer in {WAIT_SECONDS} s")
            time.sleep(1)


def main():
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080").rstrip("/")
    health = wait_until_ready(base)
    if not health["model_loaded"]:
        sys.exit("FAILED: the server is up but the model is not loaded")

    body = json.loads((ROOT / "examples" / f"fd001_test_engine_{ENGINE:03d}.json").read_text(encoding="utf-8"))
    with open(ROOT / "models" / "FD001" / "test_predictions.csv", encoding="utf-8") as f:
        expected = next(float(row["rul_pred"]) for row in csv.DictReader(f) if int(row["engine"]) == ENGINE)
    answer = call(f"{base}/predict", body)
    got, low, high = answer["rul"], answer["rul_low"], answer["rul_high"]
    if abs(got - expected) > 1e-6:
        sys.exit(f"FAILED: engine {ENGINE} gives RUL {got}, the thesis gives {expected}")
    if not 0 <= low <= got <= high <= call(f"{base}/model/info")["rul_max"]:
        sys.exit(f"FAILED: engine {ENGINE} gives RUL {got} outside its interval [{low}, {high}]")
    print(
        f"OK: model {health['model_version']}, engine {ENGINE}, RUL {got:.2f} cycles (same as the thesis), "
        f"interval [{low:.1f}, {high:.1f}]"
    )


if __name__ == "__main__":
    main()
