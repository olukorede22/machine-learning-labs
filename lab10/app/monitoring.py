"""Request logging, drift detection, alerting and the retraining policy (task 6)."""
import hashlib
import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = ROOT / "logs"
DEFAULT_REFERENCE = ROOT / "model" / "reference_stats.npz"

P_THRESHOLD = 0.01          # alert if the KS test p-value is below this
PSI_THRESHOLD = 0.2         # alert if the population stability index is above this
MIN_SAMPLES = 200           # a window with fewer requests is not tested (too little evidence)
FEATURES = ("mean", "std")  # per-image summary of the normalised pixels that is logged and tested
CONSECUTIVE_DAYS = 3        # retraining policy: drift alert on this many days in a row ...
ACCURACY_DROP = 0.05        # ... or accuracy more than 5 percentage points below the model-card accuracy


def input_hash(arr):
    """Short fingerprint of the input (the image itself is not stored)."""
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]


def input_features(arr):
    return {"input_mean": float(arr.mean()), "input_std": float(arr.std())}


class RequestLogger:
    """Appends one JSON line per request to <log_dir>/requests.jsonl (thread-safe)."""

    def __init__(self, log_dir=DEFAULT_LOG_DIR, filename="requests.jsonl"):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / filename
        self._lock = threading.Lock()

    def log(self, ts, **fields):
        rec = {"time": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds"), **fields}
        line = json.dumps(rec, separators=(",", ":")) + "\n"
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)


def read_log(path):
    out = []
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------------------------------------------------------- drift statistics
def load_reference(path=DEFAULT_REFERENCE):
    z = np.load(path)
    return {"mean": z["mean"], "std": z["std"]}


def psi(reference, recent, bins=10):
    """Population stability index. Bin edges are the deciles of the reference; a share of 0 is replaced by 1e-4."""
    ref, rec = np.asarray(reference, float), np.asarray(recent, float)
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(rec, edges)[0] / len(rec)
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def drift_test(reference, recent, p_threshold=P_THRESHOLD, psi_threshold=PSI_THRESHOLD):
    """KS test and PSI of one feature. Alert if p < 0.01 or PSI > 0.2."""
    res = stats.ks_2samp(reference, recent)
    value = psi(reference, recent)
    return {"ks_stat": float(res.statistic), "ks_p": float(res.pvalue), "psi": value,
            "alert": bool(res.pvalue < p_threshold or value > psi_threshold)}


def evaluate_window(reference, records, min_samples=MIN_SAMPLES):
    """records: list of log records. Returns the drift result of the window (only status-200 records count)."""
    recs = [r for r in records if r.get("status", 200) == 200 and "input_mean" in r]
    out = {"n": len(recs), "tested": len(recs) >= min_samples, "features": {}, "alert": False}
    if not out["tested"]:
        return out
    for feat in FEATURES:
        recent = np.array([r[f"input_{feat}"] for r in recs])
        out["features"][feat] = drift_test(reference[feat], recent)
    out["alert"] = any(v["alert"] for v in out["features"].values())
    return out


def by_day(records):
    days = defaultdict(list)
    for r in records:
        days[r["time"][:10]].append(r)
    return dict(sorted(days.items()))


# ---------------------------------------------------------------- retraining policy
def retraining_decision(daily, baseline_accuracy, consecutive_days=CONSECUTIVE_DAYS, accuracy_drop=ACCURACY_DROP):
    """daily: list of dicts in date order with keys 'day', 'alert' (bool) and optionally 'accuracy'.

    Policy: retrain when (a) a drift alert is raised on `consecutive_days` days in a row, or
    (b) the accuracy on labelled feedback is more than `accuracy_drop` (absolute, 5 points) below the model-card accuracy.
    Returns one entry per day and the first trigger (or None)."""
    streak, trigger, rows = 0, None, []
    for d in daily:
        streak = streak + 1 if d.get("alert") else 0
        acc = d.get("accuracy")
        acc_trigger = acc is not None and (baseline_accuracy - acc) > accuracy_drop
        reason = None
        if streak >= consecutive_days:
            reason = f"drift alert on {streak} consecutive days"
        if acc_trigger:
            msg = f"accuracy {acc:.3f} is more than {accuracy_drop * 100:.0f} points below {baseline_accuracy:.3f}"
            reason = f"{reason} and {msg}" if reason else msg
        rows.append({**d, "streak": streak, "retrain": reason is not None, "reason": reason})
        if reason and trigger is None:
            trigger = {"day": d["day"], "reason": reason}
    return {"days": rows, "first_trigger": trigger}
