"""Check a request log against the training reference (use on the live log: python scripts/check_drift.py logs/requests.jsonl)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.monitoring import by_day, evaluate_window, load_reference, read_log   # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "logs" / "requests.jsonl"
ref = load_reference()
for day, recs in by_day(read_log(path)).items():
    r = evaluate_window(ref, recs)
    if not r["tested"]:
        print(f"{day}: {r['n']} requests - fewer than 200, not tested")
        continue
    f = r["features"]
    print(f"{day}: n={r['n']}  mean: p={f['mean']['ks_p']:.2e} PSI={f['mean']['psi']:.3f} | std: p={f['std']['ks_p']:.2e} "
          f"PSI={f['std']['psi']:.3f}  -> {'DRIFT ALERT' if r['alert'] else 'ok'}")
