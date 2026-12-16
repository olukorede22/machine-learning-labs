"""Locust file: users POST real Fashion-MNIST test images to /predict.

Raw response times are recorded in an events.request listener and written (with EXACT percentiles, computed with
numpy) to the file in LAB10_LOCUST_OUT when the run ends. (Locust's own report rounds percentiles to whole ms.)
Requests in the first LAB10_WARMUP seconds are excluded from the percentiles."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, events, task

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))
from app.preprocessing import normalize_uint8  # noqa: E402

_z = np.load(ROOT / "tests" / "data" / "fixed_test_1000.npz")
PAYLOADS = [json.dumps({"image": normalize_uint8(im).tolist()}) for im in _z["images"][:200]]

OUT = os.environ.get("LAB10_LOCUST_OUT", str(ROOT / "results" / "locust_raw.json"))
WARMUP = float(os.environ.get("LAB10_WARMUP", "3"))
_samples, _fail, _t = [], [0], {}


@events.test_start.add_listener
def _start(environment, **kw):
    _samples.clear()
    _fail[0] = 0
    _t["start"] = time.time()


@events.request.add_listener
def _req(request_type, name, response_time, response_length, exception, **kw):
    if time.time() - _t.get("start", time.time()) < WARMUP:
        return
    if exception:
        _fail[0] += 1
    else:
        _samples.append(float(response_time))


@events.quitting.add_listener
def _quit(environment, **kw):
    a = np.array(_samples) if _samples else np.array([float("nan")])
    dur = max(time.time() - _t.get("start", time.time()) - WARMUP, 1e-9)
    res = {"n_ok": len(_samples), "n_fail": _fail[0], "duration_s": dur, "rps": len(_samples) / dur,
           "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
           "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "max_ms": float(a.max())}
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT).write_text(json.dumps(res, indent=2), encoding="utf-8")


class Client(HttpUser):
    wait_time = constant(0)       # closed loop: every user sends the next request as soon as the last one is answered

    @task
    def predict(self):
        self.client.post("/predict", data=random.choice(PAYLOADS), headers={"Content-Type": "application/json"})
