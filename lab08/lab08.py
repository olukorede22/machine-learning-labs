#!/usr/bin/env python
"""Lab 8: Quantization and export (tasks 1-5).

One command runs everything:        python lab08.py
Quick smoke test (about 1 minute):  python lab08.py --quick
No dataset needed (random data):    python lab08.py --synthetic --quick
Single task:  python lab08.py --task manual|dynamic|static|onnx|compare

Models (all CPU, all the same family so the comparison is fair):
  baseline   Lab 3/6 CNN (16 + 32 filters), trained here
  pruned     baseline with 50% of the filters removed (L1-norm structured pruning), then fine-tuned
  distilled  same small architecture as 'pruned', trained from scratch with knowledge distillation
  mlp        the Lab 3 MLP (only used to show where dynamic quantization really helps)
Every setting is in config.yaml.  Outputs go to results/ (tables, plots, summary.md).
"""
import argparse
import copy
import io
import json
import os
import platform
import random
import time
import warnings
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
try:
    from torch.ao.quantization import (DeQuantStub, QuantStub, convert, fuse_modules,
                                       get_default_qconfig, prepare, quantize_dynamic)
except ImportError as e:  # very new PyTorch versions may move/remove the eager quantization API
    raise SystemExit(f"This PyTorch ({torch.__version__}) has no torch.ao.quantization: {e}\n"
                     "This lab was tested with torch 2.14. Send me this message and your torch version.")

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch")

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Models.  QuantStub/DeQuantStub do nothing in float mode; static quantization needs them.
# --------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """The Lab 6 CNN (conv16 - conv32 - linear) with explicit layers so they can be fused."""

    def __init__(self, c1=16, c2=32):
        super().__init__()
        self.quant = QuantStub()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.fc = nn.Linear(c2 * 7 * 7, 10)
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        return self.dequant(self.fc(torch.flatten(x, 1)))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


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
        f"## {name}\n\n{md_table(df)}\n\n" + "\n".join(f"- {n}" for n in notes) + "\n",
        encoding="utf-8")
    print(f"\n== {name} ==\n{df.to_string(index=False)}")
    for n in notes:
        print("  *", n)


def pick_backend(pref):
    """fbgemm for Intel/AMD, qnnpack for Apple Silicon / ARM (the manual's rule)."""
    engines = torch.backends.quantized.supported_engines
    if pref == "auto":
        pref = "qnnpack" if platform.machine().lower() in ("arm64", "aarch64") else "fbgemm"
    if pref not in engines:
        alt = next((e for e in ("fbgemm", "x86", "qnnpack", "onednn") if e in engines), None)
        print(f"  [warn] backend '{pref}' not available here ({engines}); using '{alt}'")
        pref = alt
    torch.backends.quantized.engine = pref
    return pref


# --------------------------------------------------------------------------
# Data (kept in memory as tensors: Fashion-MNIST is tiny)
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
        va_idx, tr_idx = perm[: d["val_size"]], perm[d["val_size"]:]
        Xtr, Ytr, Xva, Yva = X[tr_idx], Y[tr_idx], X[va_idx], Y[va_idx]
        Xte, Yte = norm(te.data), te.targets.clone()
    if quick:
        n = cfg["quick"]["subset"]
        Xtr, Ytr, Xva, Yva, Xte, Yte = Xtr[:n[0]], Ytr[:n[0]], Xva[:n[1]], Yva[:n[1]], Xte[:n[2]], Yte[:n[2]]
    return (Xtr, Ytr), (Xva, Yva), (Xte, Yte)


# --------------------------------------------------------------------------
# Training, evaluation, pruning, distillation
# --------------------------------------------------------------------------
@torch.inference_mode()
def accuracy(model, X, Y, bs=1000):
    model.eval()
    correct = 0
    for i in range(0, len(X), bs):
        correct += (model(X[i:i + bs]).argmax(1) == Y[i:i + bs]).sum().item()
    return correct / len(X)


def fit(model, data, epochs, lr, bs, seed, name, teacher=None, T=4.0, alpha=0.3):
    """Adam training. With a teacher: loss = alpha*CE + (1-alpha)*T^2*KL(student||teacher)."""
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
            x, y = Xtr[idx], Ytr[idx]
            out = model(x)
            if teacher is None:
                loss = F.cross_entropy(out, y)
            else:
                with torch.no_grad():
                    t = teacher(x)
                kd = F.kl_div(F.log_softmax(out / T, 1), F.softmax(t / T, 1),
                              reduction="batchmean") * T * T
                loss = alpha * F.cross_entropy(out, y) + (1 - alpha) * kd
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"  [{name}] epoch {ep}/{epochs}  loss {total / n:.4f}  "
              f"val_acc {accuracy(model, Xva, Yva):.4f}  ({time.perf_counter() - t0:.1f}s)")
    model.eval()
    return model


def prune_filters(model, keep_ratio):
    """Structured pruning: keep the filters with the largest L1 norm, and rebuild a smaller CNN.
    Removing a conv1 filter removes the matching input channel of conv2; removing a conv2 filter
    removes the matching 49 input columns of the linear layer."""
    c1o, c2o = model.conv1.out_channels, model.conv2.out_channels
    k1, k2 = max(1, round(c1o * keep_ratio)), max(1, round(c2o * keep_ratio))
    keep1 = model.conv1.weight.detach().abs().sum((1, 2, 3)).topk(k1).indices.sort().values
    keep2 = model.conv2.weight.detach().abs().sum((1, 2, 3)).topk(k2).indices.sort().values
    new = SmallCNN(k1, k2)
    with torch.no_grad():
        new.conv1.weight.copy_(model.conv1.weight[keep1])
        new.conv1.bias.copy_(model.conv1.bias[keep1])
        new.conv2.weight.copy_(model.conv2.weight[keep2][:, keep1])
        new.conv2.bias.copy_(model.conv2.bias[keep2])
        new.fc.weight.copy_(model.fc.weight.view(10, c2o, 49)[:, keep2, :].reshape(10, k2 * 49))
        new.fc.bias.copy_(model.fc.bias)
    return new.eval()


def ensure_models(cfg, data, mdir, retrain):
    """Train (or load from models/) baseline, pruned, distilled and the MLP."""
    t, p, k, seed = cfg["train"], cfg["prune"], cfg["distill"], cfg["seed"]
    Xte, Yte = data[2]
    info, models = {}, {}
    mdir.mkdir(parents=True, exist_ok=True)

    def save(name, m, **meta):
        torch.save({"state": m.state_dict(), **meta}, mdir / f"{name}.pt")

    def load(name, build):
        f = mdir / f"{name}.pt"
        if f.exists() and not retrain:
            ck = torch.load(f, map_location="cpu", weights_only=True)
            m = build(ck)
            m.load_state_dict(ck["state"])
            return m.eval()
        return None

    # baseline
    m = load("baseline", lambda ck: SmallCNN(ck["c1"], ck["c2"]))
    if m is None:
        print("\nTraining baseline CNN ...")
        set_seed(seed)
        m = fit(SmallCNN(16, 32), data, t["epochs"], t["lr"], t["batch_size"], seed, "baseline")
        save("baseline", m, c1=16, c2=32)
    models["baseline"] = m

    # pruned
    m = load("pruned", lambda ck: SmallCNN(ck["c1"], ck["c2"]))
    if m is None:
        print("\nPruning baseline filters and fine-tuning ...")
        m = prune_filters(models["baseline"], p["keep_ratio"])
        info["pruned_acc_before_finetune"] = accuracy(m, Xte, Yte)
        print(f"  accuracy right after pruning (no fine-tuning): {info['pruned_acc_before_finetune']:.4f}")
        m = fit(m, data, p["finetune_epochs"], p["finetune_lr"], t["batch_size"], seed, "pruned")
        save("pruned", m, c1=m.conv1.out_channels, c2=m.conv2.out_channels,
             before=info["pruned_acc_before_finetune"])
    models["pruned"] = m

    # distilled student: same architecture as the pruned model, trained from scratch with the teacher
    m = load("distilled", lambda ck: SmallCNN(ck["c1"], ck["c2"]))
    if m is None:
        print("\nTraining distilled student (teacher = baseline) ...")
        set_seed(seed)
        pr = models["pruned"]
        m = fit(SmallCNN(pr.conv1.out_channels, pr.conv2.out_channels), data, k["epochs"], t["lr"],
                t["batch_size"], seed, "distilled", teacher=models["baseline"], T=k["T"], alpha=k["alpha"])
        save("distilled", m, c1=m.conv1.out_channels, c2=m.conv2.out_channels)
    models["distilled"] = m

    # MLP (extra: dynamic quantization is designed for Linear layers)
    m = load("mlp", lambda ck: MLP())
    if m is None:
        print("\nTraining MLP ...")
        set_seed(seed)
        m = fit(MLP(), data, t["epochs"], t["lr"], t["batch_size"], seed, "mlp")
        save("mlp", m)
    models["mlp"] = m

    ck = torch.load(mdir / "pruned.pt", map_location="cpu", weights_only=True)
    info["pruned_acc_before_finetune"] = ck.get("before", float("nan"))
    return models, info


# --------------------------------------------------------------------------
# Measurement: accuracy, size, latency (batch 1, one thread, median)
# --------------------------------------------------------------------------
def state_kb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def time_fn(fn, warmup, runs, blocks=5):
    """Latency in ms. The runs are split into blocks; the reported value is the median of the quietest
    block (a laptop CPU is noisy: other programs and clock speed changes), p95 uses all runs."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    per = max(1, runs // blocks)
    block_medians = [np.median(ts[i:i + per]) for i in range(0, runs - per + 1, per)]
    return float(min(block_medians)), float(np.percentile(ts, 95))


class Bench:
    """Measures each variant once and reuses the numbers in every table (consistent results)."""

    def __init__(self, cfg, data):
        self.cfg, self.data, self.cache = cfg, data, {}
        self.x1 = data[2][0][:1].contiguous()

    def measure(self, name, model, kind, params):
        if name in self.cache:
            return self.cache[name]
        L = self.cfg["latency"]
        prev = torch.get_num_threads()
        torch.set_num_threads(1)
        with torch.inference_mode():
            med, p95 = time_fn(lambda: model(self.x1), L["warmup"], L["runs"])
        torch.set_num_threads(prev)
        row = {"variant": name, "kind": kind, "params": params,
               "accuracy": accuracy(model, *self.data[2]), "size_kb": state_kb(model),
               "latency_ms": med, "latency_p95_ms": p95}
        self.cache[name] = row
        return row


# --------------------------------------------------------------------------
# Quantization helpers
# --------------------------------------------------------------------------
def calib_images(data, n, seed, mode="real"):
    """The calibration batch. 'real' = random training images (what the manual asks for)."""
    Xtr, Ytr = data[0]
    g = torch.Generator().manual_seed(seed)
    if mode == "real":
        return Xtr[torch.randperm(len(Xtr), generator=g)[:n]]
    if mode == "noise":
        return torch.randn(n, 1, 28, 28, generator=g)
    if mode == "one_class":
        pool = Xtr[Ytr == 0]
        return pool[torch.randperm(len(pool), generator=g)[:n]]
    if mode == "narrow":  # real images squeezed into a range 10x too small
        return calib_images(data, n, seed, "real") * 0.1
    if mode == "wide":  # real images stretched to a range 10x too large
        return calib_images(data, n, seed, "real") * 10.0
    if mode == "blank":
        return torch.zeros(n, 1, 28, 28)
    raise ValueError(mode)


def static_quantize(model, calib, backend):
    m = copy.deepcopy(model).eval()
    m = fuse_modules(m, [["conv1", "relu1"], ["conv2", "relu2"]])
    m.qconfig = get_default_qconfig(backend)
    prepare(m, inplace=True)
    with torch.inference_mode():
        for i in range(0, len(calib), 100):
            m(calib[i:i + 100])
    rng = (float("nan"), float("nan"))
    try:
        obs = m.quant.activation_post_process
        rng = (float(obs.min_val), float(obs.max_val))
    except Exception:
        pass
    return convert(m), rng


def dynamic_quantize(model):
    return quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


# --------------------------------------------------------------------------
# Task 1: manual quantization
# --------------------------------------------------------------------------
def qsym(W, bits, per_channel):
    """Symmetric quantization, zero-point 0: scale = max|W| / (2^(bits-1) - 1)."""
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        amax = W.abs().flatten(1).amax(1).view(-1, *([1] * (W.dim() - 1)))
    else:
        amax = W.abs().max()
    scale = (amax / qmax).clamp_min(1e-12)
    q = torch.clamp(torch.round(W / scale), -qmax, qmax)
    return q.to(torch.int8), scale, q * scale


def fake_quant_model(model, bits, per_channel):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for layer in (m.conv1, m.conv2, m.fc):
            layer.weight.copy_(qsym(layer.weight.detach(), bits, per_channel)[2])
    return m.eval()


def task_manual(cfg, data, models, bench, res, backend):
    m = models["baseline"]
    weights = {"conv1.weight": m.conv1.weight, "conv2.weight": m.conv2.weight, "fc.weight": m.fc.weight}
    rows, notes = [], []
    for name, W in weights.items():
        W = W.detach()
        for bits in (8, 4, 2):
            _, s_t, d_t = qsym(W, bits, False)
            _, s_c, d_c = qsym(W, bits, True)
            mse_t, mse_c = F.mse_loss(d_t, W).item(), F.mse_loss(d_c, W).item()
            rows.append({"tensor": name, "shape": "x".join(map(str, W.shape)), "bits": bits,
                         "qmax": 2 ** (bits - 1) - 1, "mse_per_tensor": mse_t, "mse_per_channel": mse_c,
                         "ratio_pt_over_pc": mse_t / mse_c if mse_c > 0 else float("nan"),
                         "theory_mse_pt(scale^2/12)": (s_t ** 2 / 12).item()})
    df = pd.DataFrame(rows)

    # sanity check of the hand-written int8 quantizer against PyTorch's own
    W = m.conv2.weight.detach()
    q_t, s_t, _ = qsym(W, 8, False)
    ref_t = torch.quantize_per_tensor(W, s_t.item(), 0, torch.qint8).int_repr()
    q_c, s_c, _ = qsym(W, 8, True)
    ref_c = torch.quantize_per_channel(W, s_c.flatten(), torch.zeros(len(s_c), dtype=torch.long), 0,
                                       torch.qint8).int_repr()
    same_t, same_c = bool((q_t == ref_t).all()), bool((q_c == ref_c).all())
    notes.append(f"Hand-written int8 quantizer equals torch.quantize_per_tensor: {same_t}; "
                 f"torch.quantize_per_channel: {same_c}.")
    c2 = df[df.tensor == "conv2.weight"].set_index("bits")
    notes.append("conv2.weight MSE per-tensor / per-channel: " + ", ".join(
        f"{b}-bit {c2.loc[b, 'mse_per_tensor']:.2e} / {c2.loc[b, 'mse_per_channel']:.2e}" for b in (8, 4, 2)))
    notes.append("Symmetric 2-bit uses qmax = 1, so every weight becomes -scale, 0 or +scale (ternary).")
    notes.append("For 8 bits the measured MSE is close to scale^2/12 (uniform rounding error); "
                 "at 2 bits the error is no longer uniform, so the formula stops matching.")
    save_study(res, "task1_manual_quantization", df, notes)

    # how much does the whole model suffer when its weights are quantized this way?
    base_acc = bench.measure("baseline fp32", m, "fp32", n_params(m))["accuracy"]
    rows = []
    for bits in (8, 4, 2):
        for pc in (False, True):
            acc = accuracy(fake_quant_model(m, bits, pc), *data[2])
            rows.append({"bits": bits, "scaling": "per-channel" if pc else "per-tensor",
                         "test_accuracy": acc, "drop_vs_fp32_pts": (base_acc - acc) * 100})
    acc_df = pd.DataFrame(rows)
    save_study(res, "task1_accuracy_vs_bits", acc_df,
               [f"fp32 baseline test accuracy = {base_acc:.4f}; all three weight tensors quantized "
                "(biases and activations stay fp32), then dequantized and evaluated."])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for tname, ls in (("conv2.weight", "-"), ("fc.weight", "--")):
        d = df[df.tensor == tname]
        ax[0].plot(d.bits, d.mse_per_tensor, "o" + ls, label=f"{tname} per-tensor")
        ax[0].plot(d.bits, d.mse_per_channel, "s" + ls, label=f"{tname} per-channel")
    ax[0].set(yscale="log", xlabel="bits", ylabel="weight MSE", title="Task 1: quantization error")
    ax[0].set_xticks([2, 4, 8])
    ax[0].legend(fontsize=8)
    for sc, mk in (("per-tensor", "o-"), ("per-channel", "s--")):
        d = acc_df[acc_df.scaling == sc]
        ax[1].plot(d.bits, d.test_accuracy, mk, label=sc)
    ax[1].axhline(base_acc, color="gray", ls=":", label="fp32")
    ax[1].set(xlabel="weight bits", ylabel="test accuracy", title="Accuracy with quantized weights")
    ax[1].set_xticks([2, 4, 8])
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(res / "task1_manual_quantization.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Task 2: dynamic PTQ   Task 3: static PTQ
# --------------------------------------------------------------------------
def variant_rows(bench, specs):
    rows = [bench.measure(*s) for s in specs]
    base = rows[0]
    out = pd.DataFrame(rows)
    out["acc_drop_pts"] = (base["accuracy"] - out["accuracy"]) * 100
    out["size_ratio"] = base["size_kb"] / out["size_kb"]
    out["speedup"] = base["latency_ms"] / out["latency_ms"]
    return out


def task_dynamic(cfg, data, models, bench, res, backend):
    b, m, mlp = models["baseline"], models["baseline"], models["mlp"]
    specs = [("baseline fp32", b, "fp32", n_params(b)),
             ("baseline dynamic int8", dynamic_quantize(b), "dynamic int8", n_params(b)),
             ("MLP fp32", mlp, "fp32", n_params(mlp)),
             ("MLP dynamic int8", dynamic_quantize(mlp), "dynamic int8", n_params(mlp))]
    df = pd.concat([variant_rows(bench, specs[:2]), variant_rows(bench, specs[2:])])
    df.insert(0, "backend", backend)
    n_lin = sum(p.numel() for p in b.fc.parameters())
    save_study(res, "task2_dynamic_quantization", df, [
        f"Backend: {backend} (fbgemm for Intel/AMD, qnnpack for Apple Silicon).",
        "Dynamic quantization stores weights as int8 and quantizes activations on the fly, but PyTorch "
        f"only supports it for Linear/RNN layers. In the CNN only the final Linear layer ({n_lin:,} of "
        f"{n_params(b):,} parameters) changes, so the saving is small.",
        "The MLP is all Linear layers, so there dynamic quantization shrinks the file about 4x.",
        "Latency: batch size 1, 1 CPU thread, "
        f"{cfg['latency']['runs']} runs after {cfg['latency']['warmup']} warm-up runs (median of the quietest "
        "of 5 blocks). Differences of a few hundredths of a millisecond are measurement noise."])


def task_static(cfg, data, models, bench, res, backend):
    b = models["baseline"]
    n, seed = cfg["quant"]["calib_images"], cfg["seed"]
    q, rng = static_quantize(b, calib_images(data, n, seed, "real"), backend)
    df = variant_rows(bench, [("baseline fp32", b, "fp32", n_params(b)),
                              ("baseline static int8", q, "static int8", n_params(b))])
    df.insert(0, "backend", backend)
    save_study(res, "task3_static_quantization", df, [
        f"Calibration: {n} random training images, observers fix the activation scale/zero-point of "
        "every layer, conv+ReLU are fused, weights are quantized per-channel and activations per-tensor.",
        f"Observed input range during calibration: [{rng[0]:.2f}, {rng[1]:.2f}]."])

    # why must the calibration subset be representative? compare different calibration sets
    rows = []
    for label, mode, k in (("500 random training images (correct)", "real", n),
                           ("10 random training images", "real", 10),
                           ("500 images of ONE class only", "one_class", n),
                           ("500 random-noise images", "noise", n),
                           ("500 real images x0.1 (range too narrow)", "narrow", n),
                           ("500 real images x10 (range too wide)", "wide", n),
                           ("500 blank (all-zero) images", "blank", n)):
        qm, (lo, hi) = static_quantize(b, calib_images(data, k, seed, mode), backend)
        rows.append({"calibration_set": label, "input_min": lo, "input_max": hi,
                     "test_accuracy": accuracy(qm, *data[2])})
    cdf = pd.DataFrame(rows)
    save_study(res, "task3_calibration_study", cdf, [
        "Same model and same weights; only the data used to set the activation ranges changes.",
        "Calibration only decides the scale and zero-point of each activation. Any reasonable set of real "
        "images spans the same pixel range, so those rows are almost identical (differences of a few "
        "hundredths of a point are noise).",
        "If the calibration data does not look like real inputs, the ranges are wrong: too narrow and real "
        "values are clipped, too wide and the 256 levels are spread thinly over values that never occur, "
        "and blank data gives no usable range at all. Compare the last rows with the first."])


# --------------------------------------------------------------------------
# Task 4: ONNX export, parity check and ONNX Runtime latency
# --------------------------------------------------------------------------
def export_onnx(model, path, opset):
    x = torch.randn(1, 1, 28, 28)
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset)
    model = copy.deepcopy(model).eval()
    try:
        torch.onnx.export(model, x, str(path), dynamo=False, **kw)  # classic exporter, no extra packages
    except Exception as e:
        print(f"  [info] legacy exporter unavailable ({type(e).__name__}); trying default exporter")
        torch.onnx.export(model, x, str(path), **kw)


def task_onnx(cfg, data, models, bench, res, backend):
    import onnx
    import onnxruntime as ort
    o, L = cfg["onnx"], cfg["latency"]
    onnx_dir = res / "onnx"
    onnx_dir.mkdir(exist_ok=True)
    Xte = data[2][0]
    n_check = min(o["check_images"], len(Xte))
    rows = []
    for name in ("baseline", "pruned", "distilled"):
        m = models[name]
        path = onnx_dir / f"{name}.onnx"
        export_onnx(m, path, o["opset"])
        onnx.checker.check_model(onnx.load(str(path)))
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        with torch.inference_mode():
            ref = m(Xte[:n_check]).numpy()
        out = sess.run(None, {"input": Xte[:n_check].numpy()})[0]
        diff = float(np.abs(out - ref).max())
        x1 = Xte[:1].numpy()
        ort_ms, _ = time_fn(lambda: sess.run(None, {"input": x1}), L["warmup"], L["runs"])
        key = "baseline fp32" if name == "baseline" else name  # same keys as task 5 -> same numbers
        torch_ms = bench.measure(key, m, "fp32", n_params(m))["latency_ms"]
        rows.append({"model": name, "images_checked": n_check, "max_abs_diff": diff,
                     f"within_{o['tol']:g}": diff < o["tol"],
                     "argmax_agreement": float((out.argmax(1) == ref.argmax(1)).mean()),
                     "onnx_size_kb": os.path.getsize(path) / 1024,
                     "pytorch_ms": torch_ms, "onnxruntime_ms": ort_ms,
                     "ort_speedup": torch_ms / ort_ms})
    df = pd.DataFrame(rows)
    save_study(res, "task4_onnx_export", df, [
        f"Exported with torch.onnx.export (opset {o['opset']}, dynamic batch axis); onnx.checker passed.",
        f"Agreement is the largest absolute difference between PyTorch and ONNX Runtime logits on "
        f"{n_check} test images; the manual requires < {o['tol']:g}.",
        "Latency: batch size 1, 1 thread, median; PyTorch eager vs ONNX Runtime (CPU provider)."])


# --------------------------------------------------------------------------
# Task 5: variants table, plots, deployment choice
# --------------------------------------------------------------------------
def task_compare(cfg, data, models, bench, res, backend):
    b, p, d = models["baseline"], models["pruned"], models["distilled"]
    calib = calib_images(data, cfg["quant"]["calib_images"], cfg["seed"], "real")
    specs = [("baseline", b, "fp32", n_params(b)),
             ("pruned", p, "fp32", n_params(p)),
             ("distilled", d, "fp32", n_params(d)),
             ("dynamic quant", dynamic_quantize(b), "dynamic int8", n_params(b)),
             ("static quant", static_quantize(b, calib, backend)[0], "static int8", n_params(b)),
             ("pruned + static quant", static_quantize(p, calib, backend)[0], "static int8", n_params(p)),
             ("distilled + static quant", static_quantize(d, calib, backend)[0], "static int8", n_params(d))]
    # cache keys: reuse the numbers already measured for the same models in tasks 1-3
    alias = {"baseline": "baseline fp32", "dynamic quant": "baseline dynamic int8",
             "static quant": "baseline static int8"}
    rows = []
    for name, m, kind, par in specs:
        r = dict(bench.measure(alias.get(name, name), m, kind, par))
        r["variant"] = name
        rows.append(r)
    df = pd.DataFrame(rows)
    df["acc_drop_pts"] = (df.accuracy.iloc[0] - df.accuracy) * 100
    df["size_ratio"] = df.size_kb.iloc[0] / df.size_kb
    df["speedup"] = df.latency_ms.iloc[0] / df.latency_ms
    df = df[["variant", "kind", "params", "accuracy", "acc_drop_pts", "size_kb", "size_ratio",
             "latency_ms", "latency_p95_ms", "speedup"]]

    # rule-based deployment picks (rules are printed so they can be defended or changed)
    base_acc, best_acc = df.accuracy.iloc[0], df.accuracy.max()
    def pick(mask, key):
        sub = df[mask]
        return sub.sort_values(key).iloc[0].variant if len(sub) else "none"
    picks = {
        "Cloud (accuracy first)": df.sort_values(["accuracy", "latency_ms"], ascending=[False, True]).iloc[0].variant,
        "Edge (within 0.5 pt of best accuracy, lowest latency)": pick(df.accuracy >= best_acc - 0.005, "latency_ms"),
        "Mobile (within 1 pt of baseline, smallest size)": pick(df.accuracy >= base_acc - 0.01, "size_kb"),
        "TinyML (within 2 pt of baseline, smallest size)": pick(df.accuracy >= base_acc - 0.02, "size_kb"),
    }
    notes = [f"{k}: **{v}**" for k, v in picks.items()]
    notes.append("These picks follow the stated rules only; the report discusses other constraints "
                 "(hardware support for int8, memory, power).")
    before = getattr(bench, "info", {}).get("pruned_acc_before_finetune")
    if before is not None and before == before:
        notes.append(f"Pruned model accuracy right after removing the filters, before fine-tuning: {before:.4f}.")
    save_study(res, "task5_variant_comparison", df, notes)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    marks = {"fp32": "o", "dynamic int8": "s", "static int8": "^"}
    for _, r in df.iterrows():
        for a, xk in ((ax[0], "latency_ms"), (ax[1], "size_kb")):
            a.scatter(r[xk], r.accuracy, marker=marks[r.kind], s=70)
            a.annotate(r.variant, (r[xk], r.accuracy), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax[0].set(xlabel="latency, batch 1 (ms)", ylabel="test accuracy", title="Accuracy vs latency")
    ax[1].set(xlabel="model size (KB)", ylabel="test accuracy", title="Accuracy vs size", xscale="log")
    for k, mk in marks.items():
        ax[0].scatter([], [], marker=mk, color="gray", label=k)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "task5_variant_comparison.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
TASKS = {"manual": task_manual, "dynamic": task_dynamic, "static": task_static,
         "onnx": task_onnx, "compare": task_compare}


def write_summary(res, env):
    parts = ["# Lab 8 results summary", "", "```", json.dumps(env, indent=2), "```"]
    for name in ("task1_manual_quantization", "task1_accuracy_vs_bits", "task2_dynamic_quantization",
                 "task3_static_quantization", "task3_calibration_study", "task4_onnx_export",
                 "task5_variant_comparison"):
        f = res / f"{name}.md"
        if f.exists():
            parts += ["", f.read_text(encoding="utf-8")]
    (res / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"\nSummary written to {res / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--task", default="all", choices=["all", *TASKS])
    ap.add_argument("--quick", action="store_true", help="small subset, 1-2 epochs (smoke test)")
    ap.add_argument("--synthetic", action="store_true", help="random data, no download")
    ap.add_argument("--retrain", action="store_true", help="ignore saved models and train again")
    a = ap.parse_args()

    cfg = load_config(a.config)
    quick = a.quick or a.synthetic
    if quick:
        cfg["train"]["epochs"] = cfg["quick"]["epochs"]
        cfg["prune"]["finetune_epochs"] = cfg["quick"]["epochs"]
        cfg["distill"]["epochs"] = cfg["quick"]["epochs"]
        cfg["latency"]["runs"] = cfg["quick"]["latency_runs"]
    tag = "_synthetic" if a.synthetic else "_quick" if a.quick else ""
    res, mdir = HERE / (cfg["output_dir"] + tag), HERE / (cfg["model_dir"] + tag)
    res.mkdir(parents=True, exist_ok=True)
    os.chdir(HERE)
    set_seed(cfg["seed"])
    backend = pick_backend(cfg["quant"]["backend"])
    env = {"torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
           "machine": platform.machine(), "cpu_count": os.cpu_count(), "quantized_backend": backend,
           "supported_engines": list(torch.backends.quantized.supported_engines),
           "mode": "synthetic" if a.synthetic else "quick" if a.quick else "full"}
    (res / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    print("Environment:", json.dumps(env))

    data = load_data(cfg, a.synthetic, a.quick)
    print(f"Data: train {len(data[0][0])}, val {len(data[1][0])}, test {len(data[2][0])}")
    models, info = ensure_models(cfg, data, mdir, a.retrain)
    bench = Bench(cfg, data)
    bench.info = info
    for name in (TASKS if a.task == "all" else [a.task]):
        TASKS[name](cfg, data, models, bench, res, backend)
    write_summary(res, env)


if __name__ == "__main__":
    main()
