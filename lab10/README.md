# Lab 10 - Deployment and MLOps (Fashion-MNIST CNN served with FastAPI)

Model: the Lab 8 baseline CNN exported to ONNX and served with ONNX Runtime.
Input: 28x28 float32, normalised `(pixel/255 - 0.2860) / 0.3530` (valid range -0.8102 ... 2.0227). Output: 10 class probabilities.

## Steps (PowerShell, inside `machine-learning-labs\lab10`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# 1  once: build the artifacts from YOUR Lab 8 model (needs torch)
python scripts/setup_artifacts.py --weights ..\lab08\models\baseline.pt --data-root ..\lab08\data

# 2  tests (the same command CI runs)
pytest -v

# 3  start the service, try it: http://127.0.0.1:8000/docs
uvicorn app.main:app --port 8000

# 4  load test, 1/10/50/100 users x 30 s  (close other programs, plugged in)
python scripts/run_load_test.py

# 5  drift simulation (7 simulated days through the real API)
python scripts/simulate_drift.py
python scripts/check_drift.py logs/requests.jsonl      # the same check on the live log
```

## Layout
- `app/` service (`main.py`), model loading (`model.py`), validation (`preprocessing.py`), logging + drift + retraining policy (`monitoring.py`)
- `tests/` preprocessing unit tests, API tests (TestClient), regression test (fixed 1000 images >= Lab 8 accuracy - 0.02), monitoring tests
- `loadtest/locustfile.py`, `scripts/` (artifact export, load-test runner, drift simulation)
- `../.github/workflows/lab10-ci.yml` CI (repository root)

## Failing CI run on purpose
GitHub -> Actions -> lab10-ci -> *Run workflow* -> tick **force_failure**. The regression threshold becomes 0.99, so the run fails.
The normal push run is the passing one.

## Docker (optional, not tested)
`docker build -t lab10 . && docker run -p 8000:8000 lab10`
