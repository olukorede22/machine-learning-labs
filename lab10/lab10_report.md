# Lab 10 – Deployment and MLOps

**Student:** Olukorede Odeinde (74363) **Course:** ML Systems Engineering **Date:** 2026-12-16
**Repository:** https://github.com/olukorede22/machine-learning-labs (folder `lab10`, workflow `.github/workflows/lab10-ci.yml`)

**Setup:** Windows 11, Intel i7-1195G7 (4C/8T), Python 3.11.8 (virtual environment), ONNX Runtime 1.32 (1 thread, CPU), FastAPI 0.168 + uvicorn (1 worker), Locust 2.48. The load generator ran on the same laptop as the server.

---

## Task 1 – Final model artifact (10 pts)

| Item | Value |
|---|---|
| Model | Lab 8 baseline CNN (conv 16 → conv 32 → linear), Fashion-MNIST |
| Artifact | `model/cnn.onnx` (ONNX opset 17, dynamic batch axis), served with ONNX Runtime |
| Why ONNX Runtime | Lab 9 showed ORT is about 6–7× faster than eager PyTorch at 1 thread; the service and CI then need no PyTorch (light install) |
| Input schema | 28×28 grayscale, float32, normalised: `(pixel/255 − 0.2860) / 0.3530`, valid range [−0.8102, 2.0227] |
| Output schema | 10 softmax probabilities (class order of Fashion-MNIST), plus predicted class, label, confidence |
| Test accuracy (full 10,000 images) | **0.8953** (same as the Lab 8 baseline) |
| ONNX vs PyTorch | max absolute output difference 5.7e-6 |
| Traceability | `model/model_card.json` stores the SHA-256 of the artifact, the schema, the accuracy and the regression threshold. A test fails if `cnn.onnx` changes without the card being regenerated. |

## Task 2 – REST service (25 pts)

`app/main.py` (FastAPI):

- **Model loaded once:** the ONNX Runtime session is created in the application's startup (`lifespan`), stored in `app.state` and shared by all requests. A test confirms that exactly one load happens and that every request uses the same session object.
- `POST /predict` – body `{"image": [[...28 floats...] × 28 rows]}` → prediction, label, confidence, 10 probabilities, latency, request id.
- `GET /health` – status, model loaded, model hash and accuracy, uptime, input/output description (503 if the model is not loaded).
- **Validation with clear 400 errors** (never a 500): wrong number of rows or columns, non-numeric or boolean pixels, NaN/inf, values outside the normalised range (a typical mistake is sending raw 0–255 pixels), missing key, invalid JSON. Example message: `'image' must have 28 rows, got 27`; `pixel values must be normalised and lie in [-0.8102, 2.0227]; found min …, max …`.

## Task 3 – Tests (20 pts)

`pytest` runs **43 tests, all passing** (locally and in CI):

| File | Tests | Content |
|---|---|---|
| `test_preprocessing.py` | 19 | normalisation formula, range constants, shape errors, non-numeric/bool/NaN/inf pixels, out-of-range values, boundary values |
| `test_api.py` | 11 | `/health`, valid prediction (10 probabilities summing to 1), deterministic output, model loaded once, 400 cases, every request logged (also rejected ones) |
| `test_regression.py` | 3 | **accuracy on the fixed 1000 test images ≥ Lab 8 accuracy − 0.02**, threshold consistency, model file matches model card hash |
| `test_monitoring.py` | 10 | KS and PSI behaviour, alert on shifted real inputs, no alert on real inputs, small windows not tested, retraining policy rules, logger |

Regression test: the 1000 images are fixed (`tests/data/fixed_test_1000.npz`, seed 42, committed so CI needs no download). Threshold = 0.8953 − 0.02 = **0.8753**; the deployed model scores **0.8930** on these images.

## Task 4 – Load test (15 pts)

Locust, closed loop (each user sends the next request as soon as the previous one returns), real test images, 30 s per level, first 3 s excluded as warm-up. Percentiles are computed exactly from the raw response times (Locust's own report rounds them). "Server" columns are the time inside `/predict` (validation + inference), taken from the request log.

| Users | Requests | Failures | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Server p50 | Server p95 | Server p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11,271 | 0 | 425 | 2.19 | 3.03 | 3.69 | 0.226 | 0.344 | 0.459 |
| 10 | 16,431 | 0 | 617 | 15.10 | 20.77 | 25.55 | 0.238 | 0.388 | 0.548 |
| 50 | 15,402 | 0 | 579 | 78.28 | 114.96 | 151.64 | 0.242 | 0.435 | 0.622 |
| 100 | 14,404 | 0 | 539 | 178.30 | 228.51 | 288.31 | 0.250 | 0.464 | 0.641 |

**Comparison with Lab 9 (offline, in-process):**

| Measurement | p50 | p95 | p99 |
|---|---:|---:|---:|
| Lab 9 PyTorch, single sample | 0.334 ms | 0.397 ms | 0.486 ms |
| Lab 10 server-side, 1 user (ONNX Runtime + validation) | 0.226 ms | 0.344 ms | 0.459 ms |
| Lab 10 client-side end to end, 1 user | 2.19 ms | 3.03 ms | 3.69 ms |

Observations:

1. **The model is not the bottleneck.** Lab 9 measured 0.032 ms median for ONNX Runtime at batch 1. The server-side p50 is 0.226 ms, so about 0.19 ms per request is spent on everything around the model: turning the nested JSON list into an array, range checks, softmax, hashing the input. The end-to-end latency at one user (2.19 ms) is about 10× the server-side time: HTTP, JSON parsing of 784 numbers, serialisation of the response and the Locust client itself.
2. **Server-side latency stays flat (0.23 → 0.25 ms p50) while client-side latency grows almost linearly with concurrency** (2.2 → 15 → 78 → 178 ms). This is queueing: one worker process handles one request at a time, so with N users each request waits for about N−1 others. It matches Little's law: 100 users / 539 req/s ≈ 186 ms mean response time.
3. **Throughput saturates at about 540–620 req/s** (peak at 10 users, then slightly lower because of more context switching). Beyond about 10 concurrent users more load only increases latency, it does not increase throughput.
4. **Zero failures** at every level, including 100 concurrent users.
5. Limits of the measurement: the load generator and the server share the same 8 logical cores, so the real capacity of the server is probably somewhat higher than measured. To scale further, use several uvicorn workers (one session per worker) or batch requests.
6. Compared with Lab 9, the Lab 9 numbers describe the model alone; the Lab 10 numbers describe the whole system. A latency target for a user-facing service must be set on the end-to-end numbers, and under load the queueing term dominates both the model and the validation.

## Task 5 – CI with GitHub Actions (15 pts)

Workflow `lab10-ci` (`.github/workflows/lab10-ci.yml`): on every push and pull request (and manually via `workflow_dispatch`) it checks out the repository, sets up Python 3.12 on `ubuntu-latest`, installs `lab10/requirements.txt` (FastAPI, ONNX Runtime, NumPy, SciPy, pytest, no PyTorch) and runs `pytest -v` in `lab10`.

| Run | Trigger | Result | Evidence |
|---|---|---|---|
| #1 | push of commit `030f1e4` | **passed** – `43 passed, 1 warning` (26 s) | screenshot: Actions list and the log of the "Run tests" step |
| #2 | manual run with `force_failure = true` | **failed** – `1 failed, 42 passed`, exit code 1 | screenshot: `AssertionError: accuracy 0.8930 on the fixed 1000 images is below the threshold 0.9900 (Lab 8 accuracy - 0.02)` |

The deliberately failing run sets the environment variable `LAB10_MIN_ACCURACY=0.99`, which replaces the regression threshold by a value the model cannot reach. It shows that the regression test really blocks a bad model: nothing else changes between the two runs. The remaining warning (`httpx` with `starlette.testclient` is deprecated) comes from the test library and does not affect the result.

## Task 6 – Monitoring (25 pts)

### 6.1 Request logging
Every request (also rejected ones) is appended to `logs/requests.jsonl`, one JSON object per line: `time` (UTC, ms), `request_id`, `status`, `input_hash` (SHA-256 prefix of the normalised input; the image itself is not stored), `prediction`, `confidence`, `latency_ms`, and two input summaries (`input_mean`, `input_std`, the per-image mean and standard deviation of the normalised pixels). Rejected requests are logged with `status: 400` and the error text.

### 6.2 Drift detection
- **Reference:** per-image mean and std of 10,000 random training images (`model/reference_stats.npz`).
- **Tests per window (one day, at least 200 requests):** two-sample Kolmogorov–Smirnov test (`scipy.stats.ks_2samp`) and PSI (decile bins of the reference), for both features.
- **Alert rule:** p < 0.01 **or** PSI > 0.2 on either feature.

### 6.3 Drift simulation (`scripts/simulate_drift.py`)
Seven simulated days × 500 requests, sent through the real API (the application's clock is simulated so the log has seven real dates). Days 1–2: unmodified test images. Day 3: mild shift (+0.10). Days 4–7: strong shift (+0.50 and Gaussian noise σ = 0.30), clipped to the valid input range so every request is valid (this is drift, not an input error). Full table: `results/drift_simulation.md`; log: `logs/simulated/requests.jsonl`; alerts: `logs/simulated/alerts.jsonl`.

| Day | Scenario | KS p (mean) | PSI (mean) | KS p (std) | PSI (std) | Alert | Alert streak | Accuracy |
|---|---|---:|---:|---:|---:|:--:|---:|---:|
| 12-01, 12-02 | clean | – | – | – | – | no | 0 | ≈ 0.89 |
| 12-03 | mild shift | 2.95e-07 | 0.109 | 0.855 | 0.019 | **YES** | 1 | – |
| 12-04 | strong shift | 2.55e-111 | 2.888 | 1.25e-15 | 0.963 | **YES** | 2 | 0.556 |
| 12-05 | strong shift | 4.06e-96 | 2.913 | 1.82e-13 | 0.916 | **YES** | 3 | 0.528 |
| 12-06 | strong shift | 6.07e-111 | 2.969 | 2.55e-13 | 0.899 | **YES** | 4 | 0.576 |
| 12-07 | strong shift | 4.26e-108 | 2.919 | 2.39e-13 | 0.899 | **YES** | 5 | 0.552 |

(The two clean days raised no alert and have no entry in the alert log; their exact p-values and accuracy are in `results/drift_simulation.md`.)

Findings:
- The clean days gave no alert; the **mild shift was already detected** (KS on the mean, p = 3e-7), although its PSI (0.109) stayed below 0.2. This is why both statistics are combined with "or": KS is sensitive with 500 samples, PSI measures the size of the shift.
- The strong shift is detected with a large margin (PSI ≈ 2.9, p ≈ 0).
- **Accuracy fell from 0.895 to about 0.55** under the strong shift, so the alert corresponds to a real loss in model quality, not only to a statistical difference.
- The alert log (`logs/simulated/alerts.jsonl`) contains one `DRIFT_ALERT` line per alerting day (2026-12-03 … 2026-12-07) and the retraining triggers, e.g.
  `{"time": "2026-12-05T23:59:59+00:00", "type": "RETRAINING_TRIGGER", "policy": "drift_rule", "day": "2026-12-05", "reason": "drift alert on 3 consecutive days"}`

### 6.4 Retraining trigger policy
Retrain (and re-run the regression test and the load test on the new artifact before deploying) when **either**:
1. a drift alert is raised on **3 consecutive days**, or
2. the accuracy on labelled feedback is **more than 5 percentage points below** the model-card accuracy (0.8953, i.e. below 0.8453).

A single-day alert is only investigated (data pipeline, new device, new product category). Implemented in `retraining_decision()` and tested in `test_monitoring.py`.

In the simulation: rule 1 alone fires on **2026-12-05** (alerts on days 3, 4, 5 – the mild-shift day counts); rule 2 fires on **2026-12-04** (accuracy 0.556 < 0.845). Rule 1 needs no labels, so it is the only one that works in real time; rule 2 is faster here but depends on labelled data, which in production usually arrives late or only for a sample.

### 6.5 Two sources of hidden technical debt
1. **Training–serving skew through duplicated preprocessing (glue code and an undeclared coupling).** The normalisation constants (mean 0.2860, std 0.3530) and the image layout were defined in the Lab 8 training code and are repeated in the service (`app/preprocessing.py`), in the artifact export script and in the drift reference. The model file alone does not contain them. If anyone changes the training normalisation or the data source, the service keeps running and returns plausible probabilities with lower accuracy, and no exception tells anyone. Mitigations in this project: the input contract is stored in the model card, the API rejects values outside the valid range (this catches raw 0–255 pixels), and the regression test runs on raw images through the same preprocessing. Not solved: there is no single shared module between training and serving, so a change in one place can still drift from the other.
2. **Monitoring that is itself a fragile data dependency, plus a missing feedback loop.** The drift check depends on a frozen reference sample, on hand-chosen thresholds (p < 0.01, PSI > 0.2, 200 samples) and on only two summary features of the image (mean and std). Distribution changes that keep mean and std (rotation, a different object mix, blur) are invisible to it, and the thresholds were not calibrated on real traffic. The accuracy rule needs labels that the service does not collect, and the retraining itself is a manual process: the policy produces an alert, not an automatic pipeline. The configuration (thresholds, model path, reference) is spread over code constants and environment variables.

Additional smaller debt: `requirements.txt` uses lower bounds only (`>=`), so a new library release can break CI without any change in the repository; the artifact (`cnn.onnx`, 10,000-sample reference, test set) is committed to git and has to be regenerated by hand with `setup_artifacts.py` when the model changes.

## Task 7 – Commit (5 pts) and project milestone

Pushed to `master` of `olukorede22/machine-learning-labs` as commit `030f1e4` ("Lab 10: FastAPI service, tests, CI, load test, drift monitoring"), containing the application, tests, scripts, model artifacts, results, simulated logs and the workflow. Docker is optional; a `Dockerfile` is included but was not built or tested.

**Individual project milestone – deployed prototype:** the deployed prototype is the Fashion-MNIST CNN service described above, built to the Lab 10 specification (28×28 input). The GTSRB pipeline from Lab 8 can be served the same way by replacing the artifact, the schema and the reference statistics; the tests, CI, load test and monitoring code do not depend on the dataset.

## Reproduction
```
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python scripts/setup_artifacts.py --weights ..\lab08\models\baseline.pt --data-root ..\lab08\data
pytest -v
python scripts/run_load_test.py
python scripts/simulate_drift.py
```
