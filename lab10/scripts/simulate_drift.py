"""Task 6: drift simulation through the REAL API.

7 simulated days x N requests are posted to /predict (in-process TestClient, simulated clock, so the log has real
timestamps of 7 different days). Days 1-2: clean test images. Day 3: mild shift. Days 4-7: strong shift (brighter + noise).
Every day the log of that day is compared with the training reference (KS test + PSI); alerts are written to
logs/simulated/alerts.jsonl and the retraining policy is applied.

  python scripts/simulate_drift.py [--per-day 500]
Output: logs/simulated/requests.jsonl, logs/simulated/alerts.jsonl, results/drift_simulation.md, results/drift_simulation.png"""
import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.main import create_app                                    # noqa: E402
from app.monitoring import (MIN_SAMPLES, by_day, evaluate_window, load_reference, read_log,   # noqa: E402
                            retraining_decision)
from app.preprocessing import MAX_VALUE, MIN_VALUE, normalize_uint8   # noqa: E402

START = datetime(2026, 12, 1, 6, 0, tzinfo=timezone.utc).timestamp()
SCENARIO = [  # (description, shift added to the normalised pixels, noise sigma)
    ("clean", 0.0, 0.0), ("clean", 0.0, 0.0), ("mild shift", 0.10, 0.05),
    ("strong shift", 0.50, 0.30), ("strong shift", 0.50, 0.30), ("strong shift", 0.50, 0.30), ("strong shift", 0.50, 0.30)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-day", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out_dir = ROOT / "logs" / "simulated"
    shutil.rmtree(out_dir, ignore_errors=True)
    (ROOT / "results").mkdir(exist_ok=True)

    z = np.load(ROOT / "tests" / "data" / "fixed_test_1000.npz")
    X = normalize_uint8(z["images"])
    Y = z["labels"]
    card = json.loads((ROOT / "model" / "model_card.json").read_text())
    ref = load_reference()

    clock = {"t": START}
    app = create_app(log_dir=out_dir, clock=lambda: clock["t"])
    correct = {}
    with TestClient(app) as c:
        for d, (_, shift, noise) in enumerate(SCENARIO):
            ok = 0
            idx = rng.choice(len(X), a.per_day, replace=True)
            for k, i in enumerate(idx):
                clock["t"] = START + d * 86400 + k * (50000 / a.per_day)
                img = X[i] + shift + (rng.normal(0, noise, X[i].shape) if noise else 0)
                img = np.clip(img, MIN_VALUE, MAX_VALUE).astype(np.float32)       # still a VALID input: drift, not an error
                r = c.post("/predict", json={"image": img.tolist()})
                assert r.status_code == 200, r.text
                ok += int(r.json()["prediction"] == Y[i])
            correct[d] = ok / a.per_day

    records = read_log(out_dir / "requests.jsonl")
    days = by_day(records)
    daily, alerts = [], []
    for (day, recs), (desc, shift, noise) in zip(days.items(), SCENARIO):
        res = evaluate_window(ref, recs, MIN_SAMPLES)
        acc = correct[len(daily)]
        row = {"day": day, "scenario": desc, "n": res["n"], "alert": res["alert"], "accuracy": acc,
               "ks_p_mean": res["features"]["mean"]["ks_p"], "psi_mean": res["features"]["mean"]["psi"],
               "ks_p_std": res["features"]["std"]["ks_p"], "psi_std": res["features"]["std"]["psi"]}
        daily.append(row)
        if res["alert"]:
            alerts.append({"time": f"{day}T23:59:59+00:00", "type": "DRIFT_ALERT", "n": res["n"],
                           "features": {k: {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in v.items()}
                                        for k, v in res["features"].items()},
                           "rule": "KS p < 0.01 or PSI > 0.2"})
    pol = retraining_decision(daily, card["test_accuracy_full"])
    pol_drift = retraining_decision([{"day": r["day"], "alert": r["alert"]} for r in daily], card["test_accuracy_full"])   # rule 1 alone
    with open(out_dir / "alerts.jsonl", "w", encoding="utf-8") as f:
        for al in alerts:
            f.write(json.dumps(al) + "\n")
        for name, p_ in (("drift_rule", pol_drift), ("any_rule", pol)):
            if p_["first_trigger"]:
                f.write(json.dumps({"time": f"{p_['first_trigger']['day']}T23:59:59+00:00", "type": "RETRAINING_TRIGGER",
                                    "policy": name, **p_["first_trigger"]}) + "\n")

    md = ["# Drift simulation (7 simulated days, real API calls)", "",
          f"{a.per_day} requests/day; reference = 10,000 training images; alert if KS p < 0.01 or PSI > 0.2 (on per-image mean or std); "
          f"model-card accuracy {card['test_accuracy_full']:.4f}.", "",
          "| Day | Scenario | n | KS p (mean) | PSI (mean) | KS p (std) | PSI (std) | Alert | Alert streak | Accuracy | Retrain |",
          "|---|---|---:|---:|---:|---:|---:|:--:|---:|---:|:--:|"]
    for r, p in zip(daily, pol["days"]):
        md.append(f"| {r['day']} | {r['scenario']} | {r['n']} | {r['ks_p_mean']:.2e} | {r['psi_mean']:.3f} | {r['ks_p_std']:.2e} | "
                  f"{r['psi_std']:.3f} | {'**YES**' if r['alert'] else 'no'} | {p['streak']} | {r['accuracy']:.3f} | {'**YES**' if p['retrain'] else 'no'} |")
    md.append("")
    md.append(f"**Retraining trigger (both rules):** {pol['first_trigger']['day']} - {pol['first_trigger']['reason']}" if pol["first_trigger"]
              else "**Retraining trigger (both rules):** none")
    md.append("")
    md.append(f"**Drift rule alone (alert on 3 consecutive days, no labels needed):** {pol_drift['first_trigger']['day']} - {pol_drift['first_trigger']['reason']}"
              if pol_drift["first_trigger"] else "**Drift rule alone:** no trigger")
    (ROOT / "results" / "drift_simulation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nlogs: {out_dir / 'requests.jsonl'} ({len(records)} lines), {out_dir / 'alerts.jsonl'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].hist(ref["mean"], bins=60, density=True, alpha=.6, label="training reference")
        ax[0].hist([r["input_mean"] for r in days[list(days)[-1]]], bins=60, density=True, alpha=.6, label="day 7 (drifted)")
        ax[0].set_xlabel("per-image mean of normalised pixels"); ax[0].legend()
        ax[1].plot(range(1, 8), [r["psi_mean"] for r in daily], "o-", label="PSI (mean)")
        ax[1].plot(range(1, 8), [r["psi_std"] for r in daily], "s-", label="PSI (std)")
        ax[1].axhline(0.2, color="r", ls="--", label="alert threshold 0.2")
        ax[1].set_xlabel("day"); ax[1].set_ylabel("PSI"); ax[1].legend()
        fig.tight_layout()
        fig.savefig(ROOT / "results" / "drift_simulation.png", dpi=130)
    except ImportError:
        print("matplotlib not installed: plot skipped")


if __name__ == "__main__":
    main()
