"""Lab 9: Benchmarking and acceleration concepts.

One script, seven tasks (all settings in config.yaml, all outputs in results/):
  1 protocol    written benchmark protocol (results/protocol.md), created BEFORE any measurement
  2 latency     single-sample latency: p50/p95/p99, histogram, cold-start effects
  3 throughput  throughput against batch size, where it stops improving
  4 threads     speedup against thread count, with the ideal linear speedup
  5 roofline    matmul FLOP/s, element-wise add bandwidth, compute- vs memory-bound classification
  6 energy      energy and carbon of one training run and one inference run (CodeCarbon)
  7 compare     PyTorch vs ONNX Runtime, same protocol, is the gap larger than run-to-run variation?

Run:  python lab09.py            (full run)      python lab09.py --quick   (1-2 minute smoke test)
      python lab09.py --task latency|throughput|threads|roofline|energy|compare|protocol
"""
import argparse
import gc
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

warnings.filterwarnings("ignore", category=UserWarning, module="torch")
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger("codecarbon").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Model: the Lab 6 / Lab 8 CNN (about 20k parameters, about 2 MFLOP per image)
# --------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self, c1=16, c2=32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc = nn.Linear(c2 * 7 * 7, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc(torch.flatten(x, 1))


# FLOPs (multiply-add = 2) and memory traffic of the CNN, used in the roofline plot (task 5).
CNN_FLOPS = 2 * (16 * 28 * 28 * 9 + 32 * 14 * 14 * 16 * 9 + 1568 * 10)        # per image
CNN_WEIGHT_BYTES = 4 * 20490                                                   # read once per batch
# eager-mode traffic per image: every op reads its input and writes its output once (floats)
CNN_ACT_BYTES = 4 * (784 + 12544 + 2 * 12544 + 12544 + 3136 + 3136 + 6272 + 2 * 6272 + 6272 + 1568 + 1568 + 10)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def md_table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v)
                                       for v in r) + " |")
    return "\n".join(lines)


def save_study(res, name, df, notes):
    df.to_csv(res / f"{name}.csv", index=False)
    (res / f"{name}.md").write_text(
        f"## {name}\n\n{md_table(df)}\n\n" + "\n".join(f"- {n}" for n in notes) + "\n", encoding="utf-8")
    print(f"\n== {name} ==\n{df.to_string(index=False)}")
    for n in notes:
        print("  *", n)


def cpu_name():
    try:
        import cpuinfo
        name = cpuinfo.get_cpu_info().get("brand_raw")
        if name:
            return name
    except Exception:
        pass
    return platform.processor() or platform.machine()


def cpu_counts():
    logical = os.cpu_count() or 1
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or logical
    except Exception:
        physical = logical
    return physical, logical


def check_conditions():
    """Evidence for 'controlled conditions': power source and background CPU load."""
    out = {"time": datetime.now().isoformat(timespec="seconds")}
    try:
        import psutil
        b = psutil.sensors_battery()
        out["on_ac_power"] = None if b is None else bool(b.power_plugged)   # None = no battery (desktop)
        out["battery_percent"] = None if b is None else round(b.percent, 1)
        out["background_cpu_load_percent"] = psutil.cpu_percent(interval=3)  # 3 s average, nothing of ours running
        out["available_ram_gb"] = round(psutil.virtual_memory().available / 1e9, 1)
        f = psutil.cpu_freq()
        out["cpu_freq_mhz"] = None if f is None else round(f.current)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    warn = []
    if out.get("on_ac_power") is False:
        warn.append("laptop is running on battery: plug it in (the manual requires it)")
    if out.get("background_cpu_load_percent", 0) > 15:
        warn.append(f"background CPU load is {out['background_cpu_load_percent']}%: close other applications")
    out["warnings"] = warn
    for w in warn:
        print(f"  [WARNING] {w}")
    return out


class Ctx:
    """Everything the tasks share."""


def set_threads(n):
    torch.set_num_threads(int(n))


def measure(fn, warmup, reps):
    """Time fn(): `warmup` untimed-for-the-result calls (their times are kept to show cold-start effects),
    then `reps` timed calls. Returns (warmup_ms, rep_ms). GC is paused so a collection cannot hit one sample."""
    gc.collect()
    gc.disable()
    try:
        with torch.inference_mode():
            w = np.empty(warmup)
            for i in range(warmup):
                t0 = time.perf_counter()
                fn()
                w[i] = (time.perf_counter() - t0) * 1e3
            ts = np.empty(reps)
            for i in range(reps):
                t0 = time.perf_counter()
                fn()
                ts[i] = (time.perf_counter() - t0) * 1e3
    finally:
        gc.enable()
    return w, ts


def pct(ts):
    ts = np.asarray(ts, dtype=float)
    return {"p50": float(np.percentile(ts, 50)), "p95": float(np.percentile(ts, 95)),
            "p99": float(np.percentile(ts, 99)), "mean": float(ts.mean()), "std": float(ts.std(ddof=1)),
            "min": float(ts.min()), "max": float(ts.max()), "cv_pct": float(ts.std(ddof=1) / ts.mean() * 100)}


# --------------------------------------------------------------------------
# Data and model
# --------------------------------------------------------------------------
def make_synthetic(n, seed):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = torch.randn(n, 1, 28, 28, generator=g) * 0.5 + (y.float().view(-1, 1, 1, 1) - 4.5) * 0.15
    return x, y


def load_data(cfg, synthetic, quick):
    d, seed = cfg["data"], cfg["seed"]
    if synthetic:
        (Xtr, Ytr), (Xva, Yva), (Xte, Yte) = (make_synthetic(5000, seed), make_synthetic(1000, seed + 1),
                                              make_synthetic(1000, seed + 2))
    else:
        from torchvision import datasets
        tr = datasets.FashionMNIST(d["root"], train=True, download=True)
        te = datasets.FashionMNIST(d["root"], train=False, download=True)
        norm = lambda t: ((t.float() / 255.0 - d["mean"]) / d["std"]).unsqueeze(1)
        X, Y = norm(tr.data), tr.targets.clone()
        perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
        va, trn = perm[: d["val_size"]], perm[d["val_size"]:]
        Xtr, Ytr, Xva, Yva = X[trn], Y[trn], X[va], Y[va]
        Xte, Yte = norm(te.data), te.targets.clone()
    if quick:
        q = cfg["quick"]
        Xtr, Ytr = Xtr[: q["train_subset"]], Ytr[: q["train_subset"]]
        Xva, Yva, Xte, Yte = Xva[:1000], Yva[:1000], Xte[: q["test_subset"]], Yte[: q["test_subset"]]
    return (Xtr, Ytr), (Xva, Yva), (Xte, Yte)


@torch.inference_mode()
def accuracy(model, X, Y, bs=1000):
    model.eval()
    return sum((model(X[i:i + bs]).argmax(1) == Y[i:i + bs]).sum().item() for i in range(0, len(X), bs)) / len(X)


def fit(model, data, epochs, lr, bs, seed):
    set_seed(seed)
    (Xtr, Ytr), (Xva, Yva), _ = data
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    n = len(Xtr)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        total, t0 = 0.0, time.perf_counter()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(Xtr[idx]), Ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"  [train] epoch {ep}/{epochs}  loss {total / n:.4f}  val_acc {accuracy(model, Xva, Yva):.4f}  "
              f"({time.perf_counter() - t0:.1f}s)")
    return model.eval()


# --------------------------------------------------------------------------
# CodeCarbon (task 6)
# --------------------------------------------------------------------------
def make_tracker(cfg, project):
    from codecarbon import OfflineEmissionsTracker
    e = cfg["energy"]
    kw = dict(project_name=project, country_iso_code=e["country_iso_code"], measure_power_secs=e["measure_power_secs"],
              log_level="error", allow_multiple_runs=True)
    try:                                   # newer CodeCarbon: no output files
        return OfflineEmissionsTracker(output_methods=[], **kw)
    except TypeError:                      # older CodeCarbon
        return OfflineEmissionsTracker(save_to_file=False, **kw)


def tracked(cfg, project, fn):
    """Run fn() under CodeCarbon. Returns (fn result, dict with seconds, energy_wh, co2_g, ...) or an error dict."""
    info = {"project": project}
    try:
        tracker = make_tracker(cfg, project)
    except Exception as e:
        info["error"] = f"CodeCarbon could not start: {type(e).__name__}: {e}"
        t0 = time.perf_counter()
        out = fn()
        info["seconds"] = time.perf_counter() - t0
        return out, info
    t0 = time.perf_counter()
    tracker.start()
    try:
        out = fn()
    finally:
        try:
            co2 = tracker.stop()
        except Exception as e:
            co2 = None
            info["error"] = f"CodeCarbon stop failed: {type(e).__name__}: {e}"
    info["seconds"] = time.perf_counter() - t0
    d = getattr(tracker, "final_emissions_data", None)
    if d is not None:
        info.update({"energy_wh": float(d.energy_consumed) * 1000.0,
                     "cpu_energy_wh": float(getattr(d, "cpu_energy", 0) or 0) * 1000.0,
                     "ram_energy_wh": float(getattr(d, "ram_energy", 0) or 0) * 1000.0,
                     "gpu_energy_wh": float(getattr(d, "gpu_energy", 0) or 0) * 1000.0,
                     "co2_g": float(d.emissions) * 1000.0,
                     "cpu_power_w": float(getattr(d, "cpu_power", 0) or 0),
                     "ram_power_w": float(getattr(d, "ram_power", 0) or 0),
                     "cpu_model": str(getattr(d, "cpu_model", "")),
                     "country": str(getattr(d, "country_name", "")) or cfg["energy"]["country_iso_code"]})
    elif co2 is not None:
        info["co2_g"] = float(co2) * 1000.0
    try:
        info["method"] = sorted({str(getattr(h, "_mode", "?")) for h in tracker._hardware})
    except Exception:
        pass
    return out, info


def ensure_model(ctx):
    """Train the CNN once (under CodeCarbon, this is the 'training run' of task 6) and cache it."""
    cfg, f, ej = ctx.cfg, ctx.model_path, ctx.res / "task6_training_energy.json"
    if f.exists() and (ej.exists() or not ctx.need_energy) and not ctx.retrain:
        ck = torch.load(f, map_location="cpu", weights_only=True)
        m = SmallCNN(ck["c1"], ck["c2"])
        m.load_state_dict(ck["state"])
        print(f"Loaded trained CNN from {f.name} (test accuracy {ck.get('test_acc', float('nan')):.4f})")
        return m.eval()
    t = cfg["train"]
    print("\nTraining the CNN" + (" (measured with CodeCarbon: this is the training run of task 6)" if ctx.need_energy else "")
          + " ...")
    set_threads(os.cpu_count() or 1)    # a normal training run uses all cores
    model = SmallCNN(16, 32)
    set_seed(cfg["seed"])
    model, info = tracked(cfg, "lab09-training", lambda: fit(model, ctx.data, t["epochs"], t["lr"],
                                                             t["batch_size"], cfg["seed"]))
    acc = accuracy(model, *ctx.data[2])
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "c1": 16, "c2": 32, "test_acc": acc}, f)
    info.update({"epochs": t["epochs"], "train_images": len(ctx.data[0][0]), "test_accuracy": acc,
                 "threads": os.cpu_count()})
    ej.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"  trained in {info['seconds']:.1f}s, test accuracy {acc:.4f}")
    return model


def export_onnx(model, path, opset=17):
    x = torch.randn(1, 1, 28, 28)
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset)
    import copy
    model = copy.deepcopy(model).eval()
    try:
        torch.onnx.export(model, x, str(path), dynamo=False, **kw)
    except Exception as e:
        print(f"  [info] legacy exporter unavailable ({type(e).__name__}); trying default exporter")
        torch.onnx.export(model, x, str(path), **kw)


# --------------------------------------------------------------------------
# Inputs: distinct test images per call (seeded), so no call is "the same cached array"
# --------------------------------------------------------------------------
def input_batches(ctx, bs, n_batches=64):
    X = ctx.data[2][0]
    rng = np.random.default_rng(ctx.cfg["seed"])
    idx = rng.integers(0, len(X), size=(n_batches, bs))
    return [X[i].contiguous() for i in idx]


def torch_fn(ctx, bs, model=None):
    model = model or ctx.model
    model.eval()
    xs, st = input_batches(ctx, bs), [0]

    def fn():
        x = xs[st[0] % len(xs)]
        st[0] += 1
        model(x)
    return fn


def ort_session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_fn(ctx, sess, bs):
    xs, st = [x.numpy() for x in input_batches(ctx, bs)], [0]

    def fn():
        x = xs[st[0] % len(xs)]
        st[0] += 1
        sess.run(None, {"input": x})
    return fn


def reps_cfg(ctx):
    return ctx.cfg["protocol"]["warmup"], ctx.cfg["protocol"]["reps"]


# --------------------------------------------------------------------------
# Task 1: written protocol (created before any measurement)
# --------------------------------------------------------------------------
def task_protocol(ctx):
    path = ctx.res / "protocol.md"
    if path.exists():
        print(f"\nProtocol already exists ({path.name}); it is NOT overwritten, so it stays older than the "
              "measurements. Delete the file only if you want to start a new benchmark.")
        return
    cfg, c = ctx.cfg, ctx.cond
    phys, logi = cpu_counts()
    p, th = cfg["protocol"], cfg["threads"]
    txt = f"""# Benchmark protocol (Lab 9, task 1)

Written automatically by `lab09.py` on {c['time']} **before any measurement was taken** (the script creates this
file first and does not overwrite it on later runs). Every number below comes from `config.yaml`.

## 1. Question
How fast and how efficiently does the Fashion-MNIST CNN run on this CPU, and are the differences I report
(batch size, threads, runtime) larger than the run-to-run variation of the measurement itself?

## 2. Checklist (Reddi, Ch. 12.4 benchmark components)
| Component | Decision for this benchmark |
|---|---|
| Task / problem definition | Single-sample (batch size 1) image classification inference; batch sizes 1-128 for throughput |
| Dataset | Fashion-MNIST official test set (10,000 images, 28x28 grey), normalised as in Lab 6; inputs are drawn with seed {cfg['seed']} |
| Model | The Lab 6/8 CNN: conv16 - conv32 - linear, 20,490 parameters, about {CNN_FLOPS / 1e6:.2f} MFLOP per image, fp32; trained for {cfg['train']['epochs']} epochs (Adam, lr {cfg['train']['lr']}, seed {cfg['seed']}) |
| Metrics | Latency percentiles p50, p95, p99 (ms); throughput (images/s); speedup and efficiency against threads; achieved GFLOP/s and GB/s; energy (Wh) and CO2e (g) |
| Baseline / reference | PyTorch eager, 1 thread, batch 1 is the reference; ONNX Runtime (CPU provider) is the comparison |
| Hardware | {cpu_name()}; {phys} physical / {logi} logical cores; {platform.platform()} |
| Software | Python {platform.python_version()}, PyTorch {torch.__version__}, NumPy {np.__version__} |
| Run rules | Warm-up {p['warmup']} calls (discarded, but recorded to show cold start), then {p['reps']} timed repetitions; seed {cfg['seed']}; timer `time.perf_counter`; garbage collection paused while timing; inference mode; threads = {th} unless the task varies them |
| Timed region | Only the model call (input tensors/arrays are prepared before; ONNX Runtime output copy is included) |
| Reporting | All results are written to `results/` with the settings; nothing is selected after seeing the numbers |

## 3. Controlled conditions
| Condition | Required | Measured at start |
|---|---|---|
| Other applications closed | yes | background CPU load {c.get('background_cpu_load_percent', 'n/a')}% (3 s average; other applications must be closed before the run) |
| Laptop plugged in | yes | on AC power: {c.get('on_ac_power', 'n/a')} (None = no battery) |
| Power plan | maximum performance, no battery saver | set manually before the run |
| Free RAM | at least 4 GB | {c.get('available_ram_gb', 'n/a')} GB free |
| Warnings raised by the script | none | {'; '.join(c['warnings']) if c['warnings'] else 'none'} |

## 4. Statistical plan (fixed before looking at results)
1. **Headline latency** = one protocol run (warm-up {p['warmup']}, {p['reps']} repetitions): p50, p95, p99.
   With only {p['reps']} samples p99 is essentially the 2nd largest value and is unreliable, so I also pool
   {cfg['latency']['trials']} independent runs and report the spread of p50/p95/p99 between runs.
2. **Cold start** = the first calls of a fresh Python process ({cfg['latency']['cold_start_processes']} processes),
   compared with the steady-state p50.
3. **Throughput** = batch size / median batch time. "Stops improving" = the first batch size after which every
   further doubling gains less than {cfg['throughput']['saturation_gain'] * 100:.0f}%.
4. **Thread scaling** = time(1 thread) / time(N threads), plotted against the ideal linear speedup N.
5. **Roofline**: matmul FLOP/s = 2 n^3 / time; element-wise add bandwidth = 3*4*N bytes / time. Workloads are classified by
   arithmetic intensity against the ridge point (peak FLOP/s / peak bandwidth) of the published CPU peaks.
6. **PyTorch vs ONNX Runtime**: {cfg['compare']['trials']} paired trials in alternating order. The difference
   counts as real only if (a) the 95% bootstrap interval of the paired difference excludes 0 **and**
   (b) the mean difference is larger than {cfg['compare']['noise_factor']:.0f} x the run-to-run standard
   deviation of the trial medians. Otherwise I report "no difference beyond noise".
7. Energy and carbon are **estimates** (CodeCarbon, offline mode, country {cfg['energy']['country_iso_code']}); see task 6.

## 5. Known threats to validity
- Laptop CPU: turbo boost and thermal throttling change the clock speed during a run.
- Operating-system scheduling and background services add noise (visible as the p99 tail).
- A tiny model is dominated by framework overhead, so results do not transfer to large models.
- Single machine, single model, one data set.
"""
    path.write_text(txt, encoding="utf-8")
    print(f"\n== task 1: protocol written to {path.name} (before any measurement) ==")


# --------------------------------------------------------------------------
# Task 2: single-sample latency
# --------------------------------------------------------------------------
def cold_probe(a):
    """Runs in a fresh process: time the first calls of a model that was just loaded."""
    set_threads(a.threads)
    ck = torch.load(a.model_path, map_location="cpu", weights_only=True)
    m = SmallCNN(ck["c1"], ck["c2"])
    m.load_state_dict(ck["state"])
    m.eval()
    g = torch.Generator().manual_seed(42)
    xs = [torch.randn(1, 1, 28, 28, generator=g) for _ in range(10)]
    out = []
    with torch.inference_mode():
        for x in xs:
            t0 = time.perf_counter()
            m(x)
            out.append((time.perf_counter() - t0) * 1e3)
    print("COLD_PROBE " + json.dumps(out))


def task_latency(ctx):
    cfg, res = ctx.cfg, ctx.res
    set_threads(cfg["threads"])
    warm, reps = reps_cfg(ctx)
    w, ts = measure(torch_fn(ctx, 1), warm, reps)
    s = pct(ts)
    # independent trials, pooled
    trials = []
    for _ in range(cfg["latency"]["trials"]):
        _, t = measure(torch_fn(ctx, 1), warm, reps)
        trials.append(t)
    pooled = np.concatenate(trials)
    sp = pct(pooled)
    tr = pd.DataFrame([{"trial": i + 1, **{k: pct(t)[k] for k in ("p50", "p95", "p99")}} for i, t in enumerate(trials)])

    # cold start: first calls in fresh processes
    probes = []
    for _ in range(cfg["latency"]["cold_start_processes"]):
        try:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--cold-probe",
                                "--model-path", str(ctx.model_path), "--threads", str(cfg["threads"])],
                               capture_output=True, text=True, timeout=180)
            line = [l for l in r.stdout.splitlines() if l.startswith("COLD_PROBE ")]
            if line:
                probes.append(json.loads(line[-1][len("COLD_PROBE "):]))
        except Exception as e:
            print(f"  [warn] cold-start probe failed: {type(e).__name__}: {e}")
    rows = [{"statistic": k, "protocol_run_ms (100 reps)": s[k],
             f"pooled_{len(pooled)}_samples_ms": sp[k]} for k in ("p50", "p95", "p99", "mean", "std", "min", "max")]
    df = pd.DataFrame(rows)
    steady = s["p50"]
    notes = [f"Protocol run: warm-up {warm}, {reps} repetitions, batch size 1, {cfg['threads']} thread(s), seed {cfg['seed']}.",
             f"p50 = {s['p50']:.4f} ms, p95 = {s['p95']:.4f} ms ({s['p95'] / s['p50']:.2f}x p50), "
             f"p99 = {s['p99']:.4f} ms ({s['p99'] / s['p50']:.2f}x p50).",
             f"Between {len(trials)} independent runs p50 varies from {tr['p50'].min():.4f} to {tr['p50'].max():.4f} ms, "
             f"p95 from {tr['p95'].min():.4f} to {tr['p95'].max():.4f} ms and p99 from {tr['p99'].min():.4f} to "
             f"{tr['p99'].max():.4f} ms: the tail percentiles move much more than the median, because with "
             f"{reps} samples p99 is decided by one or two slow calls (OS interrupts, clock changes)."]
    cold = None
    if probes:
        P = np.array(probes)
        cold = np.median(P, axis=0)
        k = next((i + 1 for i, v in enumerate(cold) if v <= 1.1 * steady), None)
        notes.append(f"Cold start (median of {len(probes)} fresh processes): call 1 = {cold[0]:.3f} ms = {cold[0] / steady:.1f}x the "
                     f"steady-state p50; call 2 = {cold[1]:.3f} ms; call 3 = {cold[2]:.3f} ms; "
                     + (f"from call {k} on it is within 10% of steady state." if k else
                        "it is still above 10% of steady state after 10 calls."))
        pd.DataFrame({"call": range(1, len(cold) + 1), "median_ms": cold, "vs_steady_p50": cold / steady}
                     ).to_csv(res / "task2_cold_start.csv", index=False)
    notes.append(f"In-process warm-up calls (model already used before): first = {w[0]:.3f} ms, "
                 f"warm-up median = {np.median(w):.3f} ms, steady p50 = {steady:.3f} ms.")
    notes.append("Causes of cold start: lazy library initialisation, thread-pool creation, memory allocation for the first "
                 "tensors, cold CPU caches and branch predictors, and the CPU leaving a low-power state. That is why the "
                 "first calls are discarded as warm-up.")
    save_study(res, "task2_latency_percentiles", df, notes)
    tr.to_csv(res / "task2_latency_trials.csv", index=False)
    np.savetxt(res / "task2_latency_samples_ms.csv", ts, header="latency_ms", comments="")

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax[0].hist(ts, bins=min(40, max(10, reps // 3)), color="#4c78a8", edgecolor="white")
    for k, c in (("p50", "#2ca02c"), ("p95", "#ff7f0e"), ("p99", "#d62728")):
        ax[0].axvline(s[k], color=c, ls="--", lw=1.6, label=f"{k} = {s[k]:.3f} ms")
    ax[0].set_xlabel("latency per image (ms)")
    ax[0].set_ylabel("count")
    ax[0].set_title(f"Single-sample latency, {reps} repetitions")
    ax[0].legend()
    x = np.arange(1, len(w) + 1)
    ax[1].plot(x, w, "o-", color="#9467bd", label="in-process warm-up calls")
    if cold is not None:
        ax[1].plot(range(1, len(cold) + 1), cold, "s-", color="#d62728", label=f"fresh process (median of {len(probes)})")
    ax[1].axhline(steady, color="#2ca02c", ls="--", label=f"steady-state p50 = {steady:.3f} ms")
    ax[1].set_xlabel("call number")
    ax[1].set_ylabel("latency (ms)")
    ax[1].set_yscale("log")
    ax[1].set_title("Cold-start effect: the first calls")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(res / "task2_latency_histogram.png", dpi=150)
    plt.close(fig)
    ctx.summary.append(f"Task 2: p50 {s['p50']:.3f} ms, p95 {s['p95']:.3f} ms, p99 {s['p99']:.3f} ms"
                       + (f"; first call {cold[0] / steady:.1f}x steady state" if cold is not None else ""))


# --------------------------------------------------------------------------
# Task 3: throughput against batch size
# --------------------------------------------------------------------------
def task_throughput(ctx):
    cfg, res = ctx.cfg, ctx.res
    set_threads(cfg["threads"])
    warm, reps = reps_cfg(ctx)
    rows = []
    for bs in cfg["throughput"]["batch_sizes"]:
        _, ts = measure(torch_fn(ctx, bs), warm, reps)
        med = float(np.median(ts))
        rows.append({"batch_size": bs, "batch_median_ms": med, "batch_p95_ms": float(np.percentile(ts, 95)),
                     "ms_per_image": med / bs, "throughput_img_s": bs / med * 1e3,
                     "thr_low_img_s": bs / np.percentile(ts, 75) * 1e3, "thr_high_img_s": bs / np.percentile(ts, 25) * 1e3})
    df = pd.DataFrame(rows)
    df["speedup_vs_bs1"] = df["throughput_img_s"] / df["throughput_img_s"].iloc[0]
    df["gain_vs_previous_%"] = (df["throughput_img_s"].pct_change() * 100).round(1)
    gains = df["throughput_img_s"].pct_change().values[1:]
    thr = cfg["throughput"]["saturation_gain"]
    last_good = max([i for i, g in enumerate(gains) if g >= thr], default=-1)
    sat_bs = int(df["batch_size"].iloc[last_good + 1])
    best = df.loc[df["throughput_img_s"].idxmax()]
    notes = [f"Threads: {cfg['threads']}; warm-up {warm}, {reps} repetitions per batch size; throughput = batch size / median batch time.",
             f"Throughput rises from {df['throughput_img_s'].iloc[0]:,.0f} img/s (batch 1) to a maximum of "
             f"{best['throughput_img_s']:,.0f} img/s at batch {int(best['batch_size'])} ({best['speedup_vs_bs1']:.1f}x).",
             (f"It stops improving at batch size {sat_bs}: every further doubling gains less than {thr * 100:.0f}%."
              if sat_bs != int(df["batch_size"].iloc[-1]) else
              f"It does not clearly stop improving within the tested range: even the last doubling (to batch {sat_bs}) still gained "
              f"{gains[-1] * 100:.0f}% (single-run noise can be several percent; repeat the run to check)."),
             f"Batch size where throughput first reaches 90% of its maximum: {int(df[df['throughput_img_s'] >= 0.9 * df['throughput_img_s'].max()]['batch_size'].iloc[0])}.",
             "Why: a larger batch amortises the fixed cost of each call (Python, operator dispatch) and reuses the weights; "
             "once the compute units or memory bandwidth are busy, more samples per call only make the call proportionally longer.",
             "The band in the plot is the 25th-75th percentile of the repetitions."]
    save_study(res, "task3_throughput_vs_batch", df, notes)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    ax[0].plot(df["batch_size"], df["throughput_img_s"], "o-", color="#4c78a8")
    ax[0].fill_between(df["batch_size"], df["thr_low_img_s"], df["thr_high_img_s"], alpha=0.25, color="#4c78a8")
    ax[0].axvline(sat_bs, color="#d62728", ls="--", label=f"stops improving at batch {sat_bs}")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(df["batch_size"])
    ax[0].set_xticklabels(df["batch_size"])
    ax[0].set_xlabel("batch size")
    ax[0].set_ylabel("throughput (images / s)")
    ax[0].set_title("Throughput vs batch size")
    ax[0].legend()
    ax[1].plot(df["batch_size"], df["batch_median_ms"], "o-", color="#f58518", label="time per batch")
    ax[1].plot(df["batch_size"], df["ms_per_image"], "s-", color="#54a24b", label="time per image")
    ax[1].set_xscale("log", base=2)
    ax[1].set_yscale("log")
    ax[1].set_xticks(df["batch_size"])
    ax[1].set_xticklabels(df["batch_size"])
    ax[1].set_xlabel("batch size")
    ax[1].set_ylabel("ms (log scale)")
    ax[1].set_title("Latency vs batch size")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(res / "task3_throughput_vs_batch.png", dpi=150)
    plt.close(fig)
    plateau = (f"stops improving at batch {sat_bs}" if sat_bs != int(df["batch_size"].iloc[-1])
               else f"no clear plateau up to batch {sat_bs}")
    ctx.summary.append(f"Task 3: {df['throughput_img_s'].iloc[0]:,.0f} img/s at batch 1 -> {best['throughput_img_s']:,.0f} img/s "
                       f"at batch {int(best['batch_size'])}; " + plateau)


# --------------------------------------------------------------------------
# Task 4: thread scaling
# --------------------------------------------------------------------------
def thread_list(cfg):
    phys, logi = cpu_counts()
    vals = sorted({logi if t == "max" else int(t) for t in cfg["scaling"]["threads"] if (t == "max" or int(t) <= logi)})
    return vals, phys, logi


def task_threads(ctx):
    cfg, res = ctx.cfg, ctx.res
    warm, reps = reps_cfg(ctx)
    sc = cfg["scaling"]
    threads, phys, logi = thread_list(cfg)
    workloads = {}
    for bs in sc["batches"]:
        workloads[f"CNN batch {bs}"] = (lambda bs=bs: torch_fn(ctx, bs), warm, reps)
    n = sc["matmul_n"]
    a, b, c = torch.randn(n, n), torch.randn(n, n), torch.empty(n, n)
    workloads[f"matmul {n}x{n}"] = (lambda: (lambda: torch.mm(a, b, out=c)), 2, sc["matmul_reps"])
    rows = []
    for name, (mk, wu, rp) in workloads.items():
        base = None
        for t in threads:
            set_threads(t)
            _, ts = measure(mk(), wu, rp)
            med = float(np.median(ts))
            base = med if base is None else base
            rows.append({"workload": name, "threads": t, "median_ms": med, "speedup": base / med,
                         "ideal_speedup": t / threads[0], "efficiency_%": base / med / (t / threads[0]) * 100})
    set_threads(cfg["threads"])
    df = pd.DataFrame(rows)
    notes = [f"This CPU: {phys} physical cores, {logi} logical processors (hyper-threads); thread counts above {phys} share physical cores.",
             f"Speedup = time with {threads[0]} thread / time with N threads; ideal = N. Warm-up {warm}, {reps} repetitions "
             f"({sc['matmul_reps']} for the matmul)."]
    for name in workloads:
        d = df[df["workload"] == name]
        top = d.loc[d["speedup"].idxmax()]
        last = d.iloc[-1]
        extra = "" if int(top["threads"]) == int(last["threads"]) else \
            f"; at {int(last['threads'])} threads {last['speedup']:.2f}x ({last['efficiency_%']:.0f}% of ideal)"
        notes.append(f"{name}: best speedup {top['speedup']:.2f}x at {int(top['threads'])} threads "
                     f"(efficiency {top['efficiency_%']:.0f}%){extra}.")
    notes.append("Small workloads scale badly: the per-call overhead and the synchronisation between threads do not shrink "
                 "when threads are added (Amdahl's law), and a batch-1 CNN does too little work per call to keep many threads busy. "
                 "A large matmul has enough independent work to scale much better, until memory bandwidth or the physical core count limits it.")
    save_study(res, "task4_thread_scaling", df, notes)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for name in workloads:
        d = df[df["workload"] == name]
        ax.plot(d["threads"], d["speedup"], "o-", label=name)
    ax.plot(threads, [t / threads[0] for t in threads], "k--", label="ideal linear speedup")
    ax.set_xticks(threads)
    ax.set_xlabel("CPU threads")
    ax.set_ylabel("speedup vs 1 thread")
    ax.set_title("Thread scaling vs ideal")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(res / "task4_thread_scaling.png", dpi=150)
    plt.close(fig)
    ctx.summary.append("Task 4: " + "; ".join(n_.split(": ", 1)[0] + " " + n_.split("best speedup ")[1].split(" (")[0]
                                              for n_ in notes if "best speedup" in n_))


# --------------------------------------------------------------------------
# Task 5: roofline-style experiment
# --------------------------------------------------------------------------
def task_roofline(ctx):
    cfg, res = ctx.cfg, ctx.res
    r, cpu = cfg["roofline"], cfg["cpu"]
    phys, logi = cpu_counts()
    nthr = logi if r["threads"] == "max" else int(r["threads"])
    set_threads(nthr)
    mm = []
    for n in r["matmul_sizes"]:
        a, b, c = torch.randn(n, n), torch.randn(n, n), torch.empty(n, n)
        _, ts = measure(lambda: torch.mm(a, b, out=c), r["warmup"], r["reps"])
        t = float(np.median(ts)) / 1e3
        mm.append({"workload": f"matmul {n}x{n}", "kind": "matmul", "size": n, "time_ms": t * 1e3,
                   "achieved_gflops": 2 * n ** 3 / t / 1e9, "achieved_gbs": np.nan,
                   "arith_intensity_flop_per_byte": 2 * n ** 3 / (3 * 4 * n * n)})
    ad = []
    for N in r["add_sizes"]:
        a, b, c = torch.randn(N), torch.randn(N), torch.empty(N)
        _, ts = measure(lambda: torch.add(a, b, out=c), r["warmup"], r["reps"] * 2)
        t = float(np.median(ts)) / 1e3
        ad.append({"workload": f"add N={N:,}", "kind": "add", "size": N, "time_ms": t * 1e3,
                   "achieved_gflops": N / t / 1e9, "achieved_gbs": 3 * 4 * N / t / 1e9,
                   "arith_intensity_flop_per_byte": N / (3 * 4 * N)})
    cn = []
    for bs in r["cnn_batches"]:
        _, ts = measure(torch_fn(ctx, bs), r["warmup"], max(r["reps"] * 5, 30))
        t = float(np.median(ts)) / 1e3
        traffic = CNN_WEIGHT_BYTES + CNN_ACT_BYTES * bs
        cn.append({"workload": f"CNN batch {bs} (eager)", "kind": "cnn", "size": bs, "time_ms": t * 1e3,
                   "achieved_gflops": CNN_FLOPS * bs / t / 1e9, "achieved_gbs": traffic / t / 1e9,
                   "arith_intensity_flop_per_byte": CNN_FLOPS * bs / traffic})
    df = pd.DataFrame(mm + ad + cn)
    big_add = df[df["kind"] == "add"].iloc[-1]
    emp_flops = df[df["kind"] == "matmul"]["achieved_gflops"].max()
    emp_bw = df[df["kind"] == "add"]["achieved_gbs"].iloc[-2:].max()      # largest arrays only: caches would inflate it
    pub = cpu.get("peak_gflops") and cpu.get("peak_gbs")
    peak_f, peak_b = (float(cpu["peak_gflops"]), float(cpu["peak_gbs"])) if pub else (emp_flops, emp_bw)
    src = f"published peaks ({cpu.get('name') or cpu_name()}; {cpu.get('source') or 'no source given'})" if pub else \
        "MEASURED values used as peaks (best matmul; best of the two largest add arrays; config.yaml `cpu:` is empty, fill it in with the published values)"
    ridge = peak_f / peak_b
    df["bound"] = np.where(df["arith_intensity_flop_per_byte"] < ridge, "memory-bound", "compute-bound")
    df["pct_of_compute_peak"] = df["achieved_gflops"] / peak_f * 100
    df["pct_of_bandwidth_peak"] = df["achieved_gbs"] / peak_b * 100
    df["attainable_gflops"] = np.minimum(peak_f, df["arith_intensity_flop_per_byte"] * peak_b)
    df["pct_of_roofline"] = df["achieved_gflops"] / df["attainable_gflops"] * 100
    notes = [f"Threads: {nthr}. Peaks: {peak_f:,.0f} GFLOP/s and {peak_b:,.1f} GB/s from {src}.",
             f"Ridge point = peak FLOP/s / peak bandwidth = {ridge:.1f} FLOP/byte. Below it a workload is memory-bound, above it compute-bound.",
             f"matmul: arithmetic intensity = 2n^3 / (3*4*n^2) = n/6 FLOP/byte ({df[df.kind == 'matmul'].arith_intensity_flop_per_byte.min():.0f} "
             f"to {df[df.kind == 'matmul'].arith_intensity_flop_per_byte.max():.0f}); best achieved {emp_flops:,.0f} GFLOP/s "
             f"({emp_flops / peak_f * 100:.0f}% of the compute peak used).",
             f"element-wise add: arithmetic intensity = N / (3*4*N) = 1/12 = 0.083 FLOP/byte, far left of the ridge, so it is memory-bound; "
             f"largest array (N={int(big_add['size']):,}) achieves {big_add['achieved_gbs']:.1f} GB/s = {big_add['achieved_gbs'] / peak_b * 100:.0f}% of the bandwidth peak.",
             "Small arrays fit in the CPU caches, so their 'bandwidth' is higher than DRAM bandwidth; only the largest array measures main memory.",
             "CNN rows use an estimated traffic (weights once per batch, every eager-mode op reads its input and writes its output once); "
             "this is an estimate, not a hardware counter. Eager PyTorch does not fuse ops, which keeps the CNN's intensity low.",
             "A workload far below its roofline is limited by something else: call overhead, too little parallel work, or cache misses."]
    if not pub:
        notes.append("WARNING: no published peaks in config.yaml, so classification uses measured maxima; look up your CPU and fill "
                     "`cpu.peak_gflops` and `cpu.peak_gbs` for the report.")
    save_study(res, "task5_roofline", df.round(4), notes)
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    xs = np.logspace(-2, 3.2, 200)
    ax.plot(xs, np.minimum(peak_f, xs * peak_b), "k-", lw=2, label=f"roofline ({'published' if pub else 'measured'} peaks)")
    ax.axvline(ridge, color="gray", ls=":", label=f"ridge point {ridge:.1f} FLOP/B")
    for kind, col, mk, lab in (("matmul", "#4c78a8", "o", "matmul"), ("add", "#d62728", "s", "element-wise add"),
                               ("cnn", "#2ca02c", "^", "CNN (eager)")):
        d = df[df["kind"] == kind]
        ax.scatter(d["arith_intensity_flop_per_byte"], d["achieved_gflops"], c=col, marker=mk, s=60, label=lab, zorder=3)
        for _, row in (d.iloc[[-1]] if kind == "add" else d).iterrows():
            ax.annotate(str(int(row["size"])) if kind != "add" else f"{int(row['size']) // 1024}K",
                        (row["arith_intensity_flop_per_byte"], row["achieved_gflops"]), textcoords="offset points",
                        xytext=(5, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte moved)")
    ax.set_ylabel("achieved performance (GFLOP/s)")
    ax.set_title("Roofline-style classification")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(res / "task5_roofline.png", dpi=150)
    plt.close(fig)
    set_threads(cfg["threads"])
    ctx.summary.append(f"Task 5: matmul up to {emp_flops:,.0f} GFLOP/s ({'published' if pub else 'measured'} peak {peak_f:,.0f}); "
                       f"add {big_add['achieved_gbs']:.1f} GB/s (peak {peak_b:,.1f}); ridge {ridge:.1f} FLOP/B; "
                       f"CPU: {cpu.get('name') or cpu_name()}")


# --------------------------------------------------------------------------
# Task 6: energy and carbon
# --------------------------------------------------------------------------
def task_energy(ctx):
    cfg, res = ctx.cfg, ctx.res
    e = cfg["energy"]
    set_threads(cfg["threads"])
    X = ctx.data[2][0]
    n = min(e["inference_images"], len(X))
    xs = [X[i:i + 1].contiguous() for i in range(n)]
    model = ctx.model.eval()
    passes = e["inference_passes"]

    def run():
        with torch.inference_mode():
            for _ in range(passes):
                for x in xs:
                    model(x)
    print(f"\nInference run: {passes} x {n} images = {passes * n:,} predictions, batch size 1, {cfg['threads']} thread(s) ...")
    _, inf = tracked(cfg, "lab09-inference", run)
    tj = ctx.res / "task6_training_energy.json"
    trn = json.loads(tj.read_text(encoding="utf-8")) if tj.exists() else {}
    n_pred = passes * n
    rows = []
    for name, d, unit_n in (("training run (%s epochs, %s images)" % (trn.get("epochs", "?"), trn.get("train_images", "?")), trn, 1),
                            (f"inference run ({n_pred:,} predictions)", inf, 1)):
        rows.append({"run": name, "seconds": d.get("seconds"), "energy_Wh": d.get("energy_wh"), "CO2e_g": d.get("co2_g"),
                     "avg_power_W": (d["energy_wh"] * 3600 / d["seconds"]) if d.get("energy_wh") and d.get("seconds") else None})
    per = None
    if inf.get("energy_wh"):
        per = {"run": "one inference (derived)", "seconds": inf["seconds"] / n_pred, "energy_Wh": inf["energy_wh"] / n_pred,
               "CO2e_g": inf["co2_g"] / n_pred, "avg_power_W": rows[1]["avg_power_W"]}
        rows.append(per)
    df = pd.DataFrame(rows)
    notes = []
    if trn.get("energy_wh") and per:
        be = trn["energy_wh"] / per["energy_Wh"]
        notes.append(f"Break-even: the energy of {be:,.0f} single-image predictions equals the energy of one training run. "
                     f"A deployed model that serves more predictions than that spends more energy on inference than it did on training "
                     f"(Reddi Ch. 18.3.4: for a widely used model, inference dominates over its lifetime).")
        notes.append(f"Training CO2e {trn['co2_g']:.3f} g; 1,000,000 predictions would emit about {per['CO2e_g'] * 1e6:.2f} g.")
    for nm, d in (("training", trn), ("inference", inf)):
        if d.get("error"):
            notes.append(f"CodeCarbon problem in the {nm} run: {d['error']}")
        if d.get("method"):
            notes.append(f"{nm}: CodeCarbon power-measurement mode(s): {', '.join(d['method'])}; CPU power used {d.get('cpu_power_w', 0):.1f} W "
                         f"(CPU model it identified: {d.get('cpu_model', '?')}).")
    notes += ["WHY THESE ARE ESTIMATES: (1) CodeCarbon reads CPU power only where the hardware exposes it (RAPL on Linux/Intel); on most "
              "Windows laptops it falls back to a model based on the CPU's TDP and its load, not a power meter at the wall; "
              "(2) RAM power is a constant per GB, not measured; (3) the carbon factor is the national average grid intensity of "
              f"{e['country_iso_code']}, not the real mix at that hour; (4) it counts only this process's share of the CPU/RAM, not "
              "the screen, the power-supply losses, cooling or the idle baseline, and not the embodied carbon of making the laptop; "
              "(5) power is sampled every "
              f"{e['measure_power_secs']} s, so short runs are coarse; (6) background programs and turbo/thermal behaviour change the "
              "numbers between runs. Treat them as order-of-magnitude figures, not exact measurements."]
    save_study(res, "task6_energy_carbon", df, notes)
    (res / "task6_energy.json").write_text(json.dumps({"training": trn, "inference": inf, "per_inference": per,
                                                       "break_even_predictions": (trn["energy_wh"] / per["energy_Wh"])
                                                       if (trn.get("energy_wh") and per) else None}, indent=2), encoding="utf-8")
    ctx.summary.append("Task 6: " + (f"training {trn.get('energy_wh', float('nan')):.3f} Wh / {trn.get('co2_g', float('nan')):.3f} g CO2e; "
                                     f"inference run {inf.get('energy_wh', float('nan')):.4f} Wh / {inf.get('co2_g', float('nan')):.4f} g"
                                     if trn.get("energy_wh") and inf.get("energy_wh") else "CodeCarbon gave no numbers, see task6_energy_carbon.md"))


# --------------------------------------------------------------------------
# Task 7: PyTorch vs ONNX Runtime, same protocol, honest statistics
# --------------------------------------------------------------------------
def paired_test(d, B, rng):
    d = np.asarray(d, dtype=float)
    mean = d.mean()
    boot = rng.choice(d, size=(B, len(d))).mean(axis=1)
    ci = np.percentile(boot, [2.5, 97.5])
    flips = rng.choice([-1.0, 1.0], size=(B, len(d)))
    p = (np.sum(np.abs((flips * d).mean(axis=1)) >= abs(mean) - 1e-15) + 1) / (B + 1)
    return mean, ci, p


def task_compare(ctx):
    import onnx
    import onnxruntime as ort
    cfg, res = ctx.cfg, ctx.res
    cp = cfg["compare"]
    set_threads(cfg["threads"])
    warm, reps = reps_cfg(ctx)
    (res / "onnx").mkdir(exist_ok=True)
    path = res / "onnx" / "cnn.onnx"
    export_onnx(ctx.model, path)
    onnx.checker.check_model(onnx.load(str(path)))
    sess = ort_session(path, cfg["threads"])
    x = input_batches(ctx, 32)[0]
    with torch.inference_mode():
        ref = ctx.model(x).numpy()
    diff = float(np.abs(ref - sess.run(None, {"input": x.numpy()})[0]).max())
    rng = np.random.default_rng(cfg["seed"])
    rows, store = [], {}
    for bs in cp["batches"]:
        ft, fo = torch_fn(ctx, bs), ort_fn(ctx, sess, bs)
        mt, mo, allt, allo = [], [], [], []
        for k in range(cp["trials"]):
            order = (("pt", ft), ("ort", fo)) if k % 2 == 0 else (("ort", fo), ("pt", ft))   # alternate who goes first
            for nm, fn in order:
                _, ts = measure(fn, warm, reps)
                (mt if nm == "pt" else mo).append(float(np.median(ts)))
                (allt if nm == "pt" else allo).append(ts)
        mt, mo = np.array(mt), np.array(mo)
        d = mt - mo
        mean, ci, p = paired_test(d, cp["bootstrap"], rng)
        sd_pt, sd_ort = mt.std(ddof=1), mo.std(ddof=1)
        sd_pool = float(np.sqrt((sd_pt ** 2 + sd_ort ** 2) / 2))
        exceeds = bool(abs(mean) > cp["noise_factor"] * sd_pool and (ci[0] > 0 or ci[1] < 0))
        faster = "ONNX Runtime" if mean > 0 else "PyTorch"
        rows.append({"batch": bs, "pytorch_median_ms": mt.mean(), "pytorch_sd_ms": sd_pt, "pytorch_cv_%": sd_pt / mt.mean() * 100,
                     "ort_median_ms": mo.mean(), "ort_sd_ms": sd_ort, "ort_cv_%": sd_ort / mo.mean() * 100,
                     "diff_ms (pt-ort)": mean, "ci95_low": ci[0], "ci95_high": ci[1], "diff_over_sd": abs(mean) / sd_pool,
                     "permutation_p": p, "ratio_pt/ort": mt.mean() / mo.mean(),
                     "exceeds_run_to_run_variation": exceeds, "faster": faster if exceeds else "no difference beyond noise"})
        store[bs] = (mt, mo)
    df = pd.DataFrame(rows)
    notes = [f"Same protocol for both runtimes: {cfg['threads']} thread(s), warm-up {warm}, {reps} repetitions per trial, {cp['trials']} paired trials in alternating order, "
             f"same inputs (seed {cfg['seed']}), CPU provider, ONNX opset 17. Outputs agree to {diff:.2e} (max abs logit difference; limit {cp['tol']}).",
             f"Run-to-run variation = standard deviation of the trial medians. Decision rule (fixed in protocol.md): the difference is real only if the "
             f"95% bootstrap CI of the paired difference excludes 0 and the mean difference exceeds {cp['noise_factor']:.0f} x the pooled run-to-run SD."]
    for _, r in df.iterrows():
        notes.append(f"Batch {int(r['batch'])}: PyTorch {r['pytorch_median_ms']:.4f} ms (CV {r['pytorch_cv_%']:.1f}%) vs ONNX Runtime "
                     f"{r['ort_median_ms']:.4f} ms (CV {r['ort_cv_%']:.1f}%); difference {r['diff_ms (pt-ort)']:.4f} ms = {r['diff_over_sd']:.1f} x run-to-run SD, "
                     f"CI [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}], p = {r['permutation_p']:.4f} -> "
                     + ("EXCEEDS run-to-run variation: " + r["faster"] + f" is faster ({max(r['ratio_pt/ort'], 1 / r['ratio_pt/ort']):.2f}x)."
                        if r["exceeds_run_to_run_variation"] else "does NOT exceed run-to-run variation: no real difference can be claimed."))
    notes.append("Limits: one machine, one small model, CPU only. ONNX Runtime is not 'faster in general': for this model part of the gap is Python and "
                 "operator-dispatch overhead in eager PyTorch, which matters less for larger models.")
    save_study(res, "task7_pytorch_vs_onnxruntime", df, notes)
    fig, ax = plt.subplots(1, len(cp["batches"]), figsize=(5.4 * len(cp["batches"]), 4.4))
    ax = np.atleast_1d(ax)
    for a_, bs in zip(ax, cp["batches"]):
        mt, mo = store[bs]
        a_.boxplot([mt, mo], widths=0.5, showmeans=True)
        for i, v in enumerate((mt, mo), start=1):
            a_.scatter(np.full(len(v), i) + np.random.default_rng(0).normal(0, 0.04, len(v)), v, color="#4c78a8", s=18, zorder=3)
        a_.set_xticks([1, 2])
        a_.set_xticklabels(["PyTorch", "ONNX Runtime"])
        a_.set_ylabel("median latency of one trial (ms)")
        a_.set_title(f"Batch {bs}: {cp['trials']} trials")
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(res / "task7_pytorch_vs_onnxruntime.png", dpi=150)
    plt.close(fig)
    ctx.summary.append("Task 7: " + "; ".join(
        f"batch {int(r['batch'])}: PyTorch {r['pytorch_median_ms']:.3f} ms vs ORT {r['ort_median_ms']:.3f} ms, "
        f"{'exceeds' if r['exceeds_run_to_run_variation'] else 'within'} run-to-run variation ({r['diff_over_sd']:.1f} SD)"
        for _, r in df.iterrows()))


TASKS = {"protocol": task_protocol, "latency": task_latency, "throughput": task_throughput,
         "threads": task_threads, "roofline": task_roofline, "energy": task_energy, "compare": task_compare}
ORDER = ["protocol", "latency", "throughput", "threads", "roofline", "energy", "compare"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--task", default="all", choices=["all", *TASKS])
    ap.add_argument("--quick", action="store_true", help="small, fast smoke test (not for the report)")
    ap.add_argument("--synthetic", action="store_true", help="random data, no download (smoke test)")
    ap.add_argument("--retrain", action="store_true", help="train the CNN again (and re-measure its energy)")
    ap.add_argument("--cold-probe", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model-path", default="", help=argparse.SUPPRESS)
    ap.add_argument("--threads", type=int, default=1, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.cold_probe:
        return cold_probe(a)

    cfg = load_config(a.config)
    quick = a.quick or a.synthetic
    if quick:
        q = cfg["quick"]
        cfg["train"]["epochs"] = q["epochs"]
        cfg["protocol"]["reps"] = q["reps"]
        cfg["latency"]["trials"] = q["trials"]
        cfg["latency"]["cold_start_processes"] = q["cold_start_processes"]
        cfg["compare"]["trials"] = q["trials"]
        cfg["compare"]["bootstrap"] = q["bootstrap"]
        cfg["roofline"]["matmul_sizes"], cfg["roofline"]["add_sizes"] = q["matmul_sizes"], q["add_sizes"]
        cfg["energy"]["inference_images"], cfg["energy"]["inference_passes"] = q["inference_images"], q["inference_passes"]
        cfg["scaling"]["matmul_n"] = 512
    tag = "_synthetic" if a.synthetic else "_quick" if a.quick else ""
    ctx = Ctx()
    ctx.cfg, ctx.retrain, ctx.summary = cfg, a.retrain, []
    ctx.res = HERE / (cfg["output_dir"] + tag)
    ctx.res.mkdir(parents=True, exist_ok=True)
    ctx.model_path = HERE / (cfg["model_dir"] + tag) / "cnn.pt"
    os.chdir(HERE)
    set_seed(cfg["seed"])
    phys, logi = cpu_counts()
    env = {"cpu": cpu_name(), "physical_cores": phys, "logical_cpus": logi, "torch": torch.__version__,
           "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
           "mode": "synthetic" if a.synthetic else "quick" if a.quick else "full"}
    try:
        import onnxruntime
        env["onnxruntime"] = onnxruntime.__version__
    except Exception:
        pass
    print("Environment:", json.dumps(env))
    print("Checking conditions (3 s of idle CPU measurement; close other applications and plug in the laptop) ...")
    ctx.cond = check_conditions()

    todo = ORDER if a.task == "all" else (["protocol", a.task] if a.task != "protocol" else ["protocol"])
    TASKS["protocol"](ctx)                      # task 1 always first, before anything is measured
    if len(todo) > 1:
        ctx.data = load_data(cfg, a.synthetic, a.quick)
        print(f"Data: train {len(ctx.data[0][0])}, val {len(ctx.data[1][0])}, test {len(ctx.data[2][0])}")
        ctx.need_energy = "energy" in todo
        ctx.model = ensure_model(ctx)
        for name in todo[1:]:
            TASKS[name](ctx)
        end = check_conditions()
        (ctx.res / "conditions.json").write_text(json.dumps({"start": ctx.cond, "end": end, "environment": env}, indent=2),
                                                 encoding="utf-8")
        s = ["# Lab 9 summary", f"CPU: {env['cpu']} ({phys} physical / {logi} logical), torch {env['torch']}, mode {env['mode']}", ""]
        s += [f"- {x}" for x in ctx.summary]
        s += ["", f"Conditions at start: AC power {ctx.cond.get('on_ac_power')}, background CPU {ctx.cond.get('background_cpu_load_percent')}%; "
                  f"at end: AC power {end.get('on_ac_power')}, background CPU {end.get('background_cpu_load_percent')}%."]
        (ctx.res / "summary.md").write_text("\n".join(s) + "\n", encoding="utf-8")
        print("\n" + "\n".join(s))
        print(f"\nAll files are in {ctx.res}")


if __name__ == "__main__":
    main()
