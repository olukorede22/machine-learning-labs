"""
Lab 7 - Compression: pruning and distillation  (Fashion-MNIST, PyTorch, CPU)

Tasks covered (numbers in brackets are the marks in the lab manual):
  1. [15] Oversized baseline CNN (~1M params): accuracy, params, size, latency
  2. [35] Magnitude pruning
          - unstructured, global and per-layer, sparsity 0..0.95, 3-epoch masked fine-tune
          - structured: remove whole conv filters by L2 norm at 10/25/50 %
          - accuracy-vs-sparsity plot for both
  3. [15] Latency + on-disk size (dense vs sparse formats), dense vs sparse kernel benchmark
  4. [30] Knowledge distillation: teacher = baseline, student ~100k params, T=4, alpha=0.5,
          student trained with and without the teacher
  5. [20] Summary table by the Ch. 9 efficiency pillars (data, model, compute, energy)

Run:
    python lab07_compression.py                # full run (~30-60 min on a laptop CPU)
    python lab07_compression.py --quick        # smoke test on a 10k subset (~3 min)

Outputs go to ./results/ (JSON, markdown tables, PNG figures, saved models).
"""
import argparse
import copy
import gzip
import io
import json
import os
import platform
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument("--data-dir", default="./data")
p.add_argument("--out", default="./results")
p.add_argument("--epochs", type=int, default=8, help="baseline training epochs")
p.add_argument("--ft-epochs", type=int, default=3, help="fine-tune epochs after pruning")
p.add_argument("--student-epochs", type=int, default=8, help="student epochs (KD and plain)")
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--ft-lr", type=float, default=5e-4)
p.add_argument("--T", type=float, default=4.0)
p.add_argument("--alpha", type=float, default=0.5)
p.add_argument("--threads", type=int, default=1, help="CPU threads used for latency timing")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--quick", action="store_true", help="10k-sample subset, 1 epoch each (smoke test)")
args = p.parse_args()

SPARSITIES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_FRACS = [0.10, 0.25, 0.50]
# Energy model (Horowitz, ISSCC 2014, 45 nm): fp32 mult 3.7 pJ + add 0.9 pJ; 32-bit DRAM read 640 pJ
PJ_PER_MAC = 4.6
PJ_PER_DRAM_WORD = 640.0

os.makedirs(args.out, exist_ok=True)
os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
DEVICE = "cpu"  # the lab is about CPU latency; keep everything on CPU
torch.set_flush_denormal(True)  # tiny weights after pruning must not hit slow denormal paths
MODELS = {}  # tag -> model, re-timed together (interleaved) at the end for a fair comparison


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------------------
# Data: load Fashion-MNIST once into tensors (much faster than a DataLoader on CPU)
# --------------------------------------------------------------------------------------
def load_fashion_mnist():
    from torchvision.datasets import FashionMNIST
    tr = FashionMNIST(args.data_dir, train=True, download=True)
    te = FashionMNIST(args.data_dir, train=False, download=True)
    mean, std = 0.2860, 0.3530  # Fashion-MNIST training-set statistics
    xtr = ((tr.data.float() / 255.0 - mean) / std).unsqueeze(1)
    xte = ((te.data.float() / 255.0 - mean) / std).unsqueeze(1)
    return xtr, tr.targets.clone(), xte, te.targets.clone()


Xtr, Ytr, Xte, Yte = load_fashion_mnist()
if args.quick:
    Xtr, Ytr = Xtr[:10000], Ytr[:10000]
    args.epochs = args.ft_epochs = args.student_epochs = 1
log(f"train {tuple(Xtr.shape)}  test {tuple(Xte.shape)}")


def batches(X, Y, bs, shuffle):
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for i in range(0, len(X), bs):
        j = idx[i:i + bs]
        yield X[j], Y[j], j


# --------------------------------------------------------------------------------------
# Model: one configurable CNN class, so the baseline, the structurally pruned nets and
# the student are all ordinary dense networks of different widths.
#   conv(c1) -> conv(c2) -> pool -> conv(c3) -> pool -> fc(hidden) -> fc(10)
# --------------------------------------------------------------------------------------
class CNN(nn.Module):
    def __init__(self, c1=16, c2=32, c3=64, hidden=300, p_drop=0.25):
        super().__init__()
        self.widths = dict(c1=c1, c2=c2, c3=c3, hidden=hidden, p_drop=p_drop)
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)
        self.drop = nn.Dropout(p_drop)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)   # 14 -> 7
        x = self.drop(F.relu(self.fc1(x.flatten(1))))
        return self.fc2(x)


BASELINE_W = dict(c1=16, c2=32, c3=64, hidden=300)   # ~967k params (oversized)
STUDENT_W = dict(c1=8, c2=16, c3=32, hidden=60)      # ~101k params, ~4x fewer MACs

# output spatial size for each conv layer (needed for MAC counting)
OUT_HW = {"conv1": 28 * 28, "conv2": 28 * 28, "conv3": 14 * 14}


def prunable(model):
    """(name, weight-parameter) for every conv/linear layer. Biases are not pruned."""
    return [(n, m.weight) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
@torch.no_grad()
def accuracy(model, X=None, Y=None):
    X = Xte if X is None else X
    Y = Yte if Y is None else Y
    model.eval()
    correct = 0
    for xb, yb, _ in batches(X, Y, 1000, False):
        correct += (model(xb).argmax(1) == yb).sum().item()
    return correct / len(X)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def n_nonzero(model):
    return sum((p != 0).sum().item() for p in model.parameters())


def size_dense_bytes(model, path):
    torch.save(model.state_dict(), path)
    return os.path.getsize(path)


def size_sparse_bytes(model, path):
    """CSR storage of the pruned weight matrices (fp32 values + int32 indices), biases dense."""
    sd = {}
    for name, t in model.state_dict().items():
        if name.endswith("weight"):
            w2d = t.reshape(t.shape[0], -1)
            csr = w2d.to_sparse_csr()
            sd[name] = dict(shape=tuple(t.shape),
                            values=csr.values().clone(),
                            col=csr.col_indices().to(torch.int32),
                            crow=csr.crow_indices().to(torch.int32))
        else:
            sd[name] = t
    torch.save(sd, path)
    return os.path.getsize(path)


def size_gzip_bytes(model):
    """gzip of the dense fp32 bytes - what a generic compressor gets out of the zeros."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(gzip.compress(buf.getvalue(), compresslevel=9))


def macs(model, effective=False):
    """Multiply-accumulates per image. effective=True counts only non-zero weights
    (the theoretical best case for a sparse kernel)."""
    total = 0
    for name, w in prunable(model):
        k = int((w != 0).sum().item()) if effective else w.numel()
        total += k * OUT_HW.get(name, 1)
    return total


def energy_uj(model, effective=False):
    """Back-of-envelope energy per image (uJ): compute + reading each weight once from DRAM.
    Activations / caches ignored -> an order-of-magnitude model, not a measurement."""
    m = macs(model, effective)
    words = n_nonzero(model) if effective else n_params(model)
    return (m * PJ_PER_MAC + words * PJ_PER_DRAM_WORD) / 1e6


@torch.no_grad()
def latency_ms(model, bs, runs=None, warmup=20):
    model.eval()
    runs = runs or (300 if bs == 1 else 60)
    x = Xte[:bs].clone()
    old = torch.get_num_threads()
    torch.set_num_threads(args.threads)
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        ts.append((time.perf_counter() - t0) * 1e3)
    torch.set_num_threads(old)
    ts.sort()
    return dict(median=statistics.median(ts), p90=ts[int(0.9 * len(ts)) - 1])


def profile(model, tag, sparse_storage=False):
    MODELS[tag] = model
    path = os.path.join(args.out, "models", f"{tag}.pt")
    r = dict(model=tag,
             acc=accuracy(model),
             params=n_params(model),
             nonzero=n_nonzero(model),
             size_dense_kb=size_dense_bytes(model, path) / 1024,
             macs_dense=macs(model),
             macs_effective=macs(model, True),
             energy_dense_uj=energy_uj(model),
             energy_effective_uj=energy_uj(model, True),
             lat_bs1=latency_ms(model, 1),
             lat_bs64=latency_ms(model, 64))
    if sparse_storage:
        r["size_csr_kb"] = size_sparse_bytes(model, path.replace(".pt", "_csr.pt")) / 1024
        r["size_gzip_kb"] = size_gzip_bytes(model) / 1024
    return r


# --------------------------------------------------------------------------------------
# Training loops
# --------------------------------------------------------------------------------------
def train(model, epochs, lr, masks=None, teacher_logits=None, tag=""):
    """Standard CE training. masks: dict name->0/1 tensor kept fixed (pruned weights stay 0).
    teacher_logits: precomputed teacher outputs on Xtr -> knowledge-distillation loss."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    named = dict(prunable(model))
    seen, t0 = 0, time.perf_counter()
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for xb, yb, idx in batches(Xtr, Ytr, args.batch, True):
            out = model(xb)
            if teacher_logits is None:
                loss = F.cross_entropy(out, yb)
            else:
                loss = kd_loss(out, teacher_logits[idx], yb, args.T, args.alpha)
            opt.zero_grad()
            loss.backward()
            if masks:
                for k, m in masks.items():
                    named[k].grad.mul_(m)          # no gradient into pruned weights
            opt.step()
            if masks:
                with torch.no_grad():
                    for k, m in masks.items():
                        named[k].mul_(m)           # hard re-apply (Adam momentum safety)
            tot += loss.item() * len(xb)
            n += len(xb)
        seen += n
        log(f"  [{tag}] epoch {ep + 1}/{epochs}  loss {tot / n:.4f}  test acc {accuracy(model):.4f}")
    return dict(train_s=time.perf_counter() - t0, samples_seen=seen)


def kd_loss(student_logits, teacher_logits, labels, T, alpha):
    """alpha * CE(student, labels) + (1 - alpha) * T^2 * KL between temperature-softened outputs.
    F.kl_div(log q_student, p_teacher) = sum p_t * (log p_t - log q_s) = KL(p_teacher || q_student),
    i.e. Hinton et al. (2015). The T^2 factor keeps soft-target gradients on the same scale as CE."""
    ce = F.cross_entropy(student_logits, labels)
    kl = F.kl_div(F.log_softmax(student_logits / T, dim=1),
                  F.softmax(teacher_logits / T, dim=1),
                  reduction="batchmean")
    return alpha * ce + (1 - alpha) * (T ** 2) * kl


# --------------------------------------------------------------------------------------
# Pruning
# --------------------------------------------------------------------------------------
@torch.no_grad()
def magnitude_masks(model, sparsity, scope):
    """Rank weights by |w| and zero the smallest `sparsity` fraction.
    scope='global': one threshold across every layer; 'layer': same fraction in each layer."""
    layers = prunable(model)
    if sparsity == 0:
        return {n: torch.ones_like(w) for n, w in layers}
    if scope == "global":
        allw = torch.cat([w.abs().flatten() for _, w in layers])
        k = int(sparsity * allw.numel())
        thr = torch.kthvalue(allw, k).values
        return {n: (w.abs() > thr).float() for n, w in layers}
    masks = {}
    for n, w in layers:
        k = int(sparsity * w.numel())
        thr = torch.kthvalue(w.abs().flatten(), k).values
        masks[n] = (w.abs() > thr).float()
    return masks


@torch.no_grad()
def apply_masks(model, masks):
    named = dict(prunable(model))
    for k, m in masks.items():
        named[k].mul_(m)


@torch.no_grad()
def structured_prune(model, frac):
    """Remove `frac` of the filters in every conv layer (smallest L2 norm), then rebuild a
    genuinely smaller dense network: next layer's input channels are sliced to match, and
    fc1's input columns are sliced per kept conv3 channel (7x7 = 49 columns per channel)."""
    keep = {}
    for name in ["conv1", "conv2", "conv3"]:
        w = getattr(model, name).weight                     # [out, in, 3, 3]
        n_keep = max(1, int(round(w.shape[0] * (1 - frac))))
        norms = w.flatten(1).norm(p=2, dim=1)
        keep[name] = norms.topk(n_keep).indices.sort().values
    w = model.widths
    small = CNN(len(keep["conv1"]), len(keep["conv2"]), len(keep["conv3"]), w["hidden"], w["p_drop"])
    prev = torch.arange(1)                                  # input image has 1 channel
    for name in ["conv1", "conv2", "conv3"]:
        src, dst = getattr(model, name), getattr(small, name)
        dst.weight.copy_(src.weight[keep[name]][:, prev])
        dst.bias.copy_(src.bias[keep[name]])
        prev = keep[name]
    cols = (prev.unsqueeze(1) * 49 + torch.arange(49)).flatten()
    small.fc1.weight.copy_(model.fc1.weight[:, cols])
    small.fc1.bias.copy_(model.fc1.bias)
    small.fc2.load_state_dict(model.fc2.state_dict())
    return small


# --------------------------------------------------------------------------------------
# Sparse-kernel micro-benchmark: is a CSR matmul faster than a dense one on CPU?
# --------------------------------------------------------------------------------------
@torch.no_grad()
def sparse_kernel_bench(W, sparsities, bs_list=(1, 64), runs=200):
    old = torch.get_num_threads()
    torch.set_num_threads(args.threads)
    rows = []
    for s in sparsities:
        Wm = W.clone()
        if s > 0:
            thr = torch.kthvalue(Wm.abs().flatten(), int(s * Wm.numel())).values
            Wm[Wm.abs() <= thr] = 0
        Wcsr = Wm.to_sparse_csr()
        for bs in bs_list:
            x = torch.randn(W.shape[1], bs)
            for fn, label in [(lambda: Wm @ x, "dense"), (lambda: torch.sparse.mm(Wcsr, x), "csr")]:
                for _ in range(20):
                    fn()
                ts = []
                for _ in range(runs):
                    t0 = time.perf_counter()
                    fn()
                    ts.append((time.perf_counter() - t0) * 1e6)
                rows.append(dict(sparsity=s, bs=bs, kernel=label, us=statistics.median(ts)))
    torch.set_num_threads(old)
    return rows


# --------------------------------------------------------------------------------------
# Helpers for reporting
# --------------------------------------------------------------------------------------
def fmt_row(r):
    return (f"| {r['model']} | {r['acc'] * 100:.2f} | {r['params']:,} | {r['nonzero']:,} | "
            f"{r['size_dense_kb']:.0f} | {r.get('size_csr_kb', float('nan')):.0f} | "
            f"{r.get('size_gzip_kb', float('nan')):.0f} | {r['macs_dense'] / 1e6:.2f} | "
            f"{r['macs_effective'] / 1e6:.2f} | {r['lat_bs1']['median']:.3f} | "
            f"{r['lat_bs64']['median']:.2f} | {r['energy_effective_uj']:.1f} |")


TABLE_HEAD = ("| model | test acc % | params | non-zero | dense .pt KB | CSR KB | gzip KB | "
              "MMACs dense | MMACs eff. | lat bs1 ms | lat bs64 ms | energy est. uJ/img |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|")


def save_json(obj, name):
    with open(os.path.join(args.out, name), "w") as f:
        json.dump(obj, f, indent=2, default=float)


# ======================================================================================
# 1. Baseline
# ======================================================================================
log("\n=== 1. Baseline (teacher) ===")
torch.manual_seed(args.seed)
baseline = CNN(**BASELINE_W)
log(f"baseline params: {n_params(baseline):,}")
base_train = train(baseline, args.epochs, args.lr, tag="baseline")
base = profile(baseline, "baseline", sparse_storage=True)
base.update(base_train)
log(json.dumps({k: base[k] for k in ["acc", "params", "size_dense_kb", "lat_bs1", "lat_bs64"]}, default=float))
save_json(base, "baseline.json")

# ======================================================================================
# 2. Magnitude pruning
# ======================================================================================
log("\n=== 2a. Unstructured magnitude pruning (global and per-layer) ===")
unstructured = []
for scope in ["global", "layer"]:
    for s in SPARSITIES:
        m = copy.deepcopy(baseline)
        masks = magnitude_masks(m, s, scope)
        apply_masks(m, masks)
        acc_before = accuracy(m)
        ft = dict(train_s=0.0, samples_seen=0)
        if s > 0:
            ft = train(m, args.ft_epochs, args.ft_lr, masks=masks, tag=f"{scope} s={s}")
        r = profile(m, f"{scope}_s{int(s * 100)}", sparse_storage=True)
        r.update(scope=scope, sparsity=s, acc_before_ft=acc_before, **ft)
        r["actual_sparsity"] = 1 - r["nonzero"] / r["params"]
        r["layer_sparsity"] = {n: 1 - m_.mean().item() for n, m_ in masks.items()}
        unstructured.append(r)
        log(f"  {scope:6s} s={s:.2f}  acc before FT {acc_before:.4f}  after FT {r['acc']:.4f}  "
            f"lat bs1 {r['lat_bs1']['median']:.3f} ms")
save_json(unstructured, "unstructured.json")

log("\n=== 2b. Structured pruning (whole filters by L2 norm) ===")
structured = []
for f in FILTER_FRACS:
    m = structured_prune(baseline, f)
    acc_before = accuracy(m)
    ft = train(m, args.ft_epochs, args.ft_lr, tag=f"structured {f}")
    r = profile(m, f"structured_f{int(f * 100)}")
    r.update(filter_frac=f, acc_before_ft=acc_before, widths=m.widths, **ft)
    r["param_reduction"] = 1 - r["params"] / base["params"]
    structured.append(r)
    log(f"  filters -{f:.0%}  widths {m.widths}  params {r['params']:,}  acc before {acc_before:.4f} "
        f"after {r['acc']:.4f}  lat bs1 {r['lat_bs1']['median']:.3f} ms")
save_json(structured, "structured.json")

# --- Plot: accuracy vs sparsity ------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for scope, c in [("global", "tab:blue"), ("layer", "tab:orange")]:
    rs = [r for r in unstructured if r["scope"] == scope]
    xs = [r["sparsity"] for r in rs]
    ax[0].plot(xs, [r["acc"] * 100 for r in rs], "o-", c=c, label=f"{scope}: after 3-ep fine-tune")
    ax[0].plot(xs, [r["acc_before_ft"] * 100 for r in rs], "o--", c=c, alpha=0.5, label=f"{scope}: before fine-tune")
xs = [r["param_reduction"] for r in structured]
ax[0].plot(xs, [r["acc"] * 100 for r in structured], "s-", c="tab:green", label="structured (filters): after FT")
ax[0].plot(xs, [r["acc_before_ft"] * 100 for r in structured], "s--", c="tab:green", alpha=0.5,
           label="structured: before FT")
ax[0].axhline(base["acc"] * 100, c="gray", ls=":", label="dense baseline")
ax[0].set(xlabel="fraction of weights removed (sparsity)", ylabel="test accuracy (%)",
          title="Accuracy vs sparsity")
ax[0].set_ylim(bottom=max(0, min(r["acc_before_ft"] for r in unstructured + structured) * 100 - 5))
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].plot([r["filter_frac"] for r in structured], [r["acc"] * 100 for r in structured], "s-",
           c="tab:green", label="after fine-tune")
ax[1].plot([r["filter_frac"] for r in structured], [r["acc_before_ft"] * 100 for r in structured], "s--",
           c="tab:green", alpha=0.5, label="before fine-tune")
for r in structured:
    ax[1].annotate(f"{r['params'] / 1e3:.0f}k params", (r["filter_frac"], r["acc"] * 100),
                   textcoords="offset points", xytext=(5, 6), fontsize=8)
ax[1].axhline(base["acc"] * 100, c="gray", ls=":", label="dense baseline")
ax[1].set(xlabel="fraction of conv filters removed (each layer)", ylabel="test accuracy (%)",
          title="Structured pruning (L2-norm filters)")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(args.out, "sparsity_curves.png"), dpi=150)
plt.close()

# ======================================================================================
# 3. Latency, size, sparse kernels
# ======================================================================================
log("\n=== 3. Dense vs sparse kernel benchmark (fc1 weight) ===")
bench = sparse_kernel_bench(baseline.fc1.weight.detach(), SPARSITIES)
for b in bench:
    log(f"  s={b['sparsity']:.2f} bs={b['bs']:2d} {b['kernel']:5s} {b['us']:8.1f} us")
save_json(bench, "sparse_kernel_bench.json")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, bs in enumerate([1, 64]):
    for k, c in [("dense", "tab:blue"), ("csr", "tab:red")]:
        rs = [b for b in bench if b["bs"] == bs and b["kernel"] == k]
        ax[i].plot([b["sparsity"] for b in rs], [b["us"] for b in rs], "o-", c=c, label=k)
    ax[i].set(title=f"fc1 (300x3136) matmul, batch {bs}, {args.threads} thread(s)",
              xlabel="sparsity", ylabel="median time (us)")
    ax[i].legend()
    ax[i].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(args.out, "sparse_kernel_bench.png"), dpi=150)
plt.close()

# ======================================================================================
# 4. Knowledge distillation
# ======================================================================================
log("\n=== 4. Knowledge distillation ===")
baseline.eval()
with torch.no_grad():  # teacher is frozen and the data are not augmented -> cache its logits once
    t_logits = torch.cat([baseline(xb) for xb, _, _ in batches(Xtr, Ytr, 1000, False)])

torch.manual_seed(args.seed)
student_plain = CNN(**STUDENT_W)
torch.manual_seed(args.seed)  # identical initialisation for a fair comparison
student_kd = CNN(**STUDENT_W)
log(f"student params: {n_params(student_plain):,}")

plain_train = train(student_plain, args.student_epochs, args.lr, tag="student plain")
kd_train = train(student_kd, args.student_epochs, args.lr, teacher_logits=t_logits, tag="student KD")
plain = profile(student_plain, "student_plain")
plain.update(plain_train)
kd = profile(student_kd, "student_kd")
kd.update(kd_train, T=args.T, alpha=args.alpha)
save_json(dict(plain=plain, kd=kd), "distillation.json")

# ======================================================================================
# 5. Tables
# ======================================================================================
log("\n=== Re-timing every model interleaved (reduces drift / noise between runs) ===")
ALL = {r["model"]: r for r in [base, plain, kd] + unstructured + structured}
times = {t: {1: [], 64: []} for t in MODELS}
for rnd in range(5):
    for t, m in MODELS.items():
        for bs in (1, 64):
            times[t][bs].append(latency_ms(m, bs, runs=100 if bs == 1 else 20, warmup=5)["median"])
for t in MODELS:
    for bs in (1, 64):
        v = sorted(times[t][bs])
        ALL[t][f"lat_bs{bs}"] = dict(median=statistics.median(v), min=v[0], max=v[-1])
save_json(base, "baseline.json")
save_json(unstructured, "unstructured.json")
save_json(structured, "structured.json")
save_json(dict(plain=plain, kd=kd), "distillation.json")

g90 = next(r for r in unstructured if r["scope"] == "global" and r["sparsity"] == 0.9)
st50 = next(r for r in structured if r["filter_frac"] == 0.5)

lines = [f"# Lab 7 results  (torch {torch.__version__}, {platform.processor() or platform.machine()}, "
         f"latency with {args.threads} thread(s){', QUICK MODE' if args.quick else ''})\n",
         "## All models\n", TABLE_HEAD, fmt_row(base)]
lines += [fmt_row(r) for r in unstructured]
lines += [fmt_row(r) for r in structured]
lines += [fmt_row(plain), fmt_row(kd)]

lines += ["\n## Unstructured pruning: accuracy before/after fine-tune\n",
          "| scope | target sparsity | acc before FT % | acc after FT % | lat bs1 ms | dense KB | CSR KB |",
          "|---|---|---|---|---|---|---|"]
for r in unstructured:
    lines.append(f"| {r['scope']} | {r['sparsity']:.2f} | {r['acc_before_ft'] * 100:.2f} | {r['acc'] * 100:.2f} | "
                 f"{r['lat_bs1']['median']:.3f} | {r['size_dense_kb']:.0f} | {r['size_csr_kb']:.0f} |")

lines += ["\n## Per-layer sparsity chosen by the global threshold at 90 %\n",
          "| layer | params | sparsity |", "|---|---|---|"]
for n, w in prunable(baseline):
    lines.append(f"| {n} | {w.numel():,} | {g90['layer_sparsity'][n]:.3f} |")

lines += ["\n## Structured pruning\n",
          "| filters removed | widths (c1,c2,c3) | params | param reduction | acc before FT % | acc after FT % | "
          "lat bs1 ms | lat bs64 ms | speed-up bs64 |", "|---|---|---|---|---|---|---|---|---|"]
for r in structured:
    w = r["widths"]
    lines.append(f"| {r['filter_frac']:.0%} | {w['c1']},{w['c2']},{w['c3']} | {r['params']:,} | "
                 f"{r['param_reduction']:.1%} | {r['acc_before_ft'] * 100:.2f} | {r['acc'] * 100:.2f} | "
                 f"{r['lat_bs1']['median']:.3f} | {r['lat_bs64']['median']:.2f} | "
                 f"{base['lat_bs64']['median'] / r['lat_bs64']['median']:.2f}x |")

lines += ["\n## Distillation (T = %.0f, alpha = %.1f)\n" % (args.T, args.alpha),
          "| model | test acc % | params | dense KB | MMACs | lat bs1 ms | lat bs64 ms | train s |",
          "|---|---|---|---|---|---|---|---|"]
for r, name in [(base, "teacher (baseline)"), (plain, "student, no teacher"), (kd, "student, KD")]:
    lines.append(f"| {name} | {r['acc'] * 100:.2f} | {r['params']:,} | {r['size_dense_kb']:.0f} | "
                 f"{r['macs_dense'] / 1e6:.2f} | {r['lat_bs1']['median']:.3f} | {r['lat_bs64']['median']:.2f} | "
                 f"{r['train_s']:.0f} |")

lines += ["\n## Sparse-kernel benchmark (fc1, median us)\n",
          "| sparsity | dense bs1 | CSR bs1 | dense bs64 | CSR bs64 |", "|---|---|---|---|---|"]
for s in SPARSITIES:
    g = {(b["bs"], b["kernel"]): b["us"] for b in bench if b["sparsity"] == s}
    lines.append(f"| {s:.2f} | {g[(1, 'dense')]:.1f} | {g[(1, 'csr')]:.1f} | {g[(64, 'dense')]:.1f} | "
                 f"{g[(64, 'csr')]:.1f} |")


def pillar_table():
    cols = [("Baseline", base), ("Global 90 % unstr.", g90), ("Structured -50 % filters", st50),
            ("Student, KD", kd)]
    head = "| pillar | metric | " + " | ".join(c for c, _ in cols) + " |"
    sep = "|---" * (len(cols) + 2) + "|"
    rows = [
        ("Data", "training samples processed (incl. fine-tune)",
         lambda r, c: f"{(r['samples_seen'] + (base['samples_seen'] if c != 'Baseline' else 0)):,}"),
        ("Data", "extra data / labels needed", lambda r, c: {
            "Baseline": "labels", "Global 90 % unstr.": "none (reuses train set)",
            "Structured -50 % filters": "none (reuses train set)",
            "Student, KD": "none - teacher soft labels"}[c]),
        ("Model", "test accuracy %", lambda r, c: f"{r['acc'] * 100:.2f}"),
        ("Model", "parameters (non-zero)", lambda r, c: f"{r['params']:,} ({r['nonzero']:,})"),
        ("Model", "best on-disk size KB", lambda r, c: f"{min(r['size_dense_kb'], r.get('size_csr_kb', 1e9)):.0f}"),
        ("Compute", "MMACs / image (dense kernels)", lambda r, c: f"{r['macs_dense'] / 1e6:.2f}"),
        ("Compute", "MMACs / image (ideal sparse)", lambda r, c: f"{r['macs_effective'] / 1e6:.2f}"),
        ("Compute", "measured latency bs1 / bs64 ms",
         lambda r, c: f"{r['lat_bs1']['median']:.3f} / {r['lat_bs64']['median']:.2f}"),
        ("Energy", "est. uJ / image, dense execution", lambda r, c: f"{r['energy_dense_uj']:.1f}"),
        ("Energy", "est. uJ / image, ideal sparse", lambda r, c: f"{r['energy_effective_uj']:.1f}"),
    ]
    out = [head, sep]
    for pillar, metric, fn in rows:
        out.append(f"| {pillar} | {metric} | " + " | ".join(fn(r, c) for c, r in cols) + " |")
    return out


lines += ["\n## Summary by Ch. 9 efficiency pillars\n"] + pillar_table()
lines += ["\nEnergy = MACs x 4.6 pJ + weights read once from DRAM x 640 pJ/word (Horowitz 2014, 45 nm). "
          "An order-of-magnitude estimate, not a measurement."]

with open(os.path.join(args.out, "results.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
log("\n".join(lines))
log(f"\nDone. See {args.out}/results.md and the PNG figures.")
