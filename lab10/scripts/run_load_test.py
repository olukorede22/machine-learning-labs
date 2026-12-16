"""Task 4: load test with Locust at concurrency 1, 10, 50, 100 against a freshly started uvicorn server.

  python scripts/run_load_test.py            # 4 x 30 s  (about 3 minutes)
  python scripts/run_load_test.py --quick    # 4 x 8 s   (smoke test)

Output: results/load_test.md, results/load_test.json.
Close other programs and keep the laptop plugged in (same protocol as Lab 9)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.monitoring import read_log  # noqa: E402

LAB9 = {"pt_p50": 0.334, "pt_p95": 0.397, "pt_p99": 0.486, "ort_median": 0.0322, "pt_median": 0.2027}   # Lab 9 offline numbers (ms)


def wait_health(url, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, nargs="+", default=[1, 10, 50, 100])
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    secs = 8 if a.quick else a.seconds
    url = f"http://127.0.0.1:{a.port}"
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    log_dir = ROOT / "logs" / "loadtest"
    shutil.rmtree(log_dir, ignore_errors=True)

    env = {**os.environ, "LAB10_LOG_DIR": str(log_dir)}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port",
                               str(a.port), "--log-level", "warning"], cwd=ROOT, env=env)
    rows = []
    try:
        if not wait_health(url):
            raise SystemExit("server did not start")
        print("server up")
        for u in a.users:
            n_before = len(read_log(log_dir / "requests.jsonl"))
            raw = out / f"locust_raw_{u}.json"
            raw.unlink(missing_ok=True)
            e = {**env, "LAB10_LOCUST_OUT": str(raw), "LAB10_WARMUP": "3"}
            print(f"--- {u} concurrent users, {secs} s")
            subprocess.run([sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"),
                            "--headless", "-u", str(u), "-r", str(u), "-t", f"{secs}s", "--host", url,
                            "--only-summary", "--loglevel", "WARNING"], cwd=ROOT, env=e, check=True)
            r = json.loads(raw.read_text())
            srv = [x["latency_ms"] for x in read_log(log_dir / "requests.jsonl")[n_before:] if x.get("status") == 200]
            r["users"] = u
            r["server_p50_ms"], r["server_p95_ms"], r["server_p99_ms"] = (float(np.percentile(srv, q)) for q in (50, 95, 99))
            rows.append(r)
            print(f"    p50 {r['p50_ms']:.1f}  p95 {r['p95_ms']:.1f}  p99 {r['p99_ms']:.1f} ms, {r['rps']:.0f} req/s, failures {r['n_fail']}")
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()

    (out / "load_test.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md = ["# Load test (Locust, closed loop, 1 uvicorn worker, ONNX Runtime 1 thread)", "",
          f"{secs} s per level, first 3 s excluded. Client latency = end-to-end HTTP time seen by Locust "
          "(percentiles computed exactly from raw samples). Server latency = time inside `/predict` (validation + inference), from the request log.", "",
          "| Users | Requests | Failures | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | server p50 | server p95 | server p99 |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['users']} | {r['n_ok'] + r['n_fail']} | {r['n_fail']} | {r['rps']:.0f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
                  f"{r['p99_ms']:.2f} | {r['server_p50_ms']:.3f} | {r['server_p95_ms']:.3f} | {r['server_p99_ms']:.3f} |")
    md += ["", "## Comparison with Lab 9 (offline, in-process)", "",
           f"- Lab 9 PyTorch single-sample latency p50/p95/p99: {LAB9['pt_p50']} / {LAB9['pt_p95']} / {LAB9['pt_p99']} ms.",
           f"- Lab 9 ONNX Runtime batch-1 median: {LAB9['ort_median']} ms (PyTorch {LAB9['pt_median']} ms).",
           f"- Here at 1 user the server-side p50 is {rows[0]['server_p50_ms']:.3f} ms and the client-side p50 is {rows[0]['p50_ms']:.2f} ms."]
    (out / "load_test.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
