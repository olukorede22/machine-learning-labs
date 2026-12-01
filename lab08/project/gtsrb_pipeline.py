#!/usr/bin/env python
"""Individual project milestone (Lab 8, task 6): GTSRB data pipeline + trained baseline + metrics.json.

Project: compact traffic-sign recognition with knowledge distillation (see lab06/project_proposal.md).
The baseline is the *student* architecture trained WITHOUT distillation, so later results can show
what distillation adds.

    python gtsrb_pipeline.py              # full run (downloads GTSRB the first time, about 300 MB)
    python gtsrb_pipeline.py --quick      # real data, tiny subset, 2 epochs (smoke test)
    python gtsrb_pipeline.py --synthetic  # random images, no download (tests the code only)

Pipeline (same ideas as Lab 4):
  1 ingest      official GTSRB train (39,209 images) and test (12,630 images)
  2 validate    counts, 43 classes, label range, image sizes -> warnings go into the data card
  3 split       train/validation split BY TRACK before any statistics are computed (no leakage)
  4 preprocess  resize to 32x32, normalise with TRAIN-only mean/std
  5 augment     train only: small rotation/shift/zoom and brightness/contrast, never a flip
  6 train       baseline CNN, model selection on validation, official test set used once at the end
  7 record      metrics.json, data_card.md, SHA256 hashes, baseline_model.pt, per-class metrics
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
NUM_CLASSES = 43


# --------------------------------------------------------------------------
# Config / helpers
# --------------------------------------------------------------------------
def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sha256_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------
# 1. Ingestion
# --------------------------------------------------------------------------
def download_gtsrb(root):
    """torchvision downloads and unpacks the official GTSRB archives (skipped if already there)."""
    from torchvision import datasets
    for split in ("train", "test"):
        datasets.GTSRB(root, split=split, download=True)


def scan_files(root):
    """Return train (path, class, group) and test (path, class) lists from the unpacked archives."""
    import csv
    base = Path(root) / "gtsrb"
    train = []
    for cdir in sorted((base / "GTSRB" / "Training").iterdir()):
        if not cdir.is_dir():
            continue
        cls = int(cdir.name)
        for f in sorted(cdir.glob("*.ppm")):
            track = f.stem.split("_")[0]  # file name = <track>_<frame>.ppm
            train.append((str(f), cls, f"{cls}_{track}"))
    test = []
    with open(base / "GT-final_test.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter=";", skipinitialspace=True):
            test.append((str(base / "GTSRB" / "Final_Test" / "Images" / row["Filename"]), int(row["ClassId"])))
    return train, test


def load_images(entries, size, label):
    """Open each image, convert to RGB, resize to size x size. Returns uint8 array + original sizes."""
    from PIL import Image
    X = np.zeros((len(entries), size, size, 3), dtype=np.uint8)
    orig = np.zeros((len(entries), 2), dtype=np.int32)
    t0 = time.perf_counter()
    for i, e in enumerate(entries):
        with Image.open(e[0]) as im:
            im = im.convert("RGB")
            orig[i] = im.size
            X[i] = np.asarray(im.resize((size, size), Image.BILINEAR))
        if (i + 1) % 5000 == 0:
            print(f"  {label}: {i + 1}/{len(entries)} images ({time.perf_counter() - t0:.0f}s)")
    return X, orig


def make_synthetic(cfg, quick):
    """Random 'signs': each class has its own colour/pattern. Only for testing the code."""
    g = np.random.default_rng(cfg["seed"])
    ntr_tracks, per_track = (8, 6) if quick else (12, 10)
    bases = [g.random((1, 1, 3)) * 0.6 + 0.2 for _ in range(NUM_CLASSES)]  # one template per class,
    patterns = [np.kron((g.random((8, 8)) > 0.5).astype(float), np.ones((4, 4)))[:, :, None]
                for _ in range(NUM_CLASSES)]                                # shared by train and test

    def build(n_tracks, frames, track_ids):
        Xs, ys, gs = [], [], []
        for c in range(NUM_CLASSES):
            base, pattern = bases[c], patterns[c]
            for t in range(n_tracks):
                for _ in range(frames):
                    img = np.clip(base + 0.3 * pattern + g.normal(0, 0.08, (32, 32, 3)), 0, 1)
                    Xs.append((img * 255).astype(np.uint8))
                    ys.append(c)
                    gs.append(f"{c}_{t}" if track_ids else f"test_{len(gs)}")
        return np.stack(Xs), np.array(ys), np.array(gs)
    Xtr, ytr, gtr = build(ntr_tracks, per_track, True)
    Xte, yte, _ = build(1, 4, False)
    orig_tr = np.full((len(Xtr), 2), 32, dtype=np.int32)
    return Xtr, ytr, gtr, orig_tr, Xte, yte


def ingest(cfg, quick, synthetic):
    d = cfg["data"]
    if synthetic:
        print("Synthetic mode: random images (code test only).")
        return make_synthetic(cfg, quick)
    cache = HERE / d["root"] / f"cache_{d['image_size']}.npz"
    if cache.exists():
        print(f"Loading preprocessed cache {cache}")
        z = np.load(cache, allow_pickle=False)
        return z["Xtr"], z["ytr"], z["gtr"], z["orig_tr"], z["Xte"], z["yte"]
    root = HERE / d["root"]
    print("Downloading / locating GTSRB (first time: about 300 MB) ...")
    download_gtsrb(str(root))
    train, test = scan_files(root)
    print(f"Found {len(train)} train and {len(test)} test files. Reading images ...")
    Xtr, orig_tr = load_images(train, d["image_size"], "train")
    Xte, _ = load_images(test, d["image_size"], "test")
    ytr = np.array([e[1] for e in train])
    gtr = np.array([e[2] for e in train])
    yte = np.array([e[1] for e in test])
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, gtr=gtr, orig_tr=orig_tr, Xte=Xte, yte=yte)
    return Xtr, ytr, gtr, orig_tr, Xte, yte


# --------------------------------------------------------------------------
# 2. Validation
# --------------------------------------------------------------------------
def validate(cfg, Xtr, ytr, gtr, orig_tr, Xte, yte, synthetic):
    ex = cfg["validation"]
    checks, warnings_ = [], []

    def check(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            warnings_.append(f"{name}: {detail}")

    check("train image count", synthetic or len(Xtr) == ex["train_images"],
          f"{len(Xtr)} (expected {ex['train_images']})")
    check("test image count", synthetic or len(Xte) == ex["test_images"],
          f"{len(Xte)} (expected {ex['test_images']})")
    check("number of classes", len(np.unique(ytr)) == NUM_CLASSES and len(np.unique(yte)) == NUM_CLASSES,
          f"train {len(np.unique(ytr))}, test {len(np.unique(yte))} (expected {NUM_CLASSES})")
    check("labels in 0..42", ytr.min() >= 0 and ytr.max() < NUM_CLASSES and yte.min() >= 0 and yte.max() < NUM_CLASSES,
          f"train [{ytr.min()},{ytr.max()}], test [{yte.min()},{yte.max()}]")
    check("image shape", Xtr.shape[1:] == Xte.shape[1:] and Xtr.shape[-1] == 3, f"{Xtr.shape[1:]}")
    check("no all-black or all-white images", not ((Xtr.reshape(len(Xtr), -1).std(1) == 0).any()),
          "checked on the training images")
    counts = np.bincount(ytr, minlength=NUM_CLASSES)
    info = {"original_size_min": int(orig_tr.min()), "original_size_max": int(orig_tr.max()),
            "class_count_min": int(counts.min()), "class_count_max": int(counts.max()),
            "imbalance_ratio": float(counts.max() / counts.min()), "tracks": int(len(np.unique(gtr)))}
    return checks, warnings_, info, counts


# --------------------------------------------------------------------------
# 3. Split by track (no leakage), 4. normalisation statistics from TRAIN only
# --------------------------------------------------------------------------
def split_by_track(ytr, gtr, val_fraction, seed):
    """GTSRB has 30 near-identical frames per physical sign (one 'track'). A random image split would
    put frames of the same sign in both train and validation, so validation would look too good.
    Here whole tracks are assigned to validation, separately for each class."""
    rng = np.random.default_rng(seed)
    val_groups = set()
    for c in range(NUM_CLASSES):
        tracks = np.unique(gtr[ytr == c])
        rng.shuffle(tracks)
        n_val = max(1, int(round(len(tracks) * val_fraction)))
        val_groups.update(tracks[:n_val].tolist())
    is_val = np.array([g in val_groups for g in gtr])
    tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0]
    assert not (set(gtr[tr_idx].tolist()) & set(gtr[va_idx].tolist())), "a track is in both splits"
    return tr_idx, va_idx


def to_tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0  # N,3,H,W in [0,1]


# --------------------------------------------------------------------------
# 5. Augmentation (vectorised, train only, no flips)
# --------------------------------------------------------------------------
def augment(x, aug, g):
    B = x.shape[0]
    r = lambda *s: torch.rand(*s, generator=g) * 2 - 1
    ang = r(B) * math.radians(aug["rotation_deg"])
    sc = 1 + r(B) * aug["zoom"]
    tx, ty = r(B) * aug["shift"], r(B) * aug["shift"]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False),
                      padding_mode="border", align_corners=False)
    bright = 1 + r(B, 1, 1, 1) * aug["brightness"]
    contrast = 1 + r(B, 1, 1, 1) * aug["contrast"]
    m = x.mean((1, 2, 3), keepdim=True)
    return (((x - m) * contrast + m) * bright).clamp(0, 1)


# --------------------------------------------------------------------------
# 6. Model, training, evaluation
# --------------------------------------------------------------------------
class SignNet(nn.Module):
    """Student architecture from the proposal: 4 conv blocks, about 0.4 M parameters."""

    def __init__(self, widths=(32, 64, 128, 256), num_classes=NUM_CLASSES):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers += [nn.Conv2d(c_in, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c_in = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, num_classes)

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


@torch.inference_mode()
def predict(model, X, mean, std, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model((X[i:i + bs] - mean) / std).argmax(1))
    return torch.cat(out).numpy()


def macro_f1_report(y_true, y_pred):
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return float(tp.sum() / cm.sum()), float(f1.mean()), pd.DataFrame(
        {"class": range(NUM_CLASSES), "support": cm.sum(1), "precision": prec, "recall": rec, "f1": f1})


def train_baseline(cfg, Xtr, ytr, Xva, yva, mean, std, quick):
    t, aug, seed = cfg["train"], cfg["augment"], cfg["seed"]
    epochs = cfg["quick"]["epochs"] if quick else t["epochs"]
    set_seed(seed)
    model = SignNet(tuple(cfg["model"]["widths"]))
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator().manual_seed(seed)
    n, best, best_state, hist = len(Xtr), -1.0, None, []
    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm, total, t0 = torch.randperm(n, generator=g), 0.0, time.perf_counter()
        for i in range(0, n, t["batch_size"]):
            idx = perm[i:i + t["batch_size"]]
            x = (augment(Xtr[idx], aug, g) - mean) / std
            loss = F.cross_entropy(model(x), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        va = float((predict(model, Xva, mean, std) == yva.numpy()).mean())
        hist.append({"epoch": ep, "train_loss": total / n, "val_accuracy": va, "seconds": time.perf_counter() - t0})
        print(f"  epoch {ep}/{epochs}  loss {total / n:.4f}  val_acc {va:.4f}  ({hist[-1]['seconds']:.0f}s)")
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)  # model selection on validation only
    return model.eval(), hist, best, time.perf_counter() - t_start


def measure_latency(model, x1, warmup, runs):
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x1)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x1)
            ts.append((time.perf_counter() - t0) * 1e3)
    torch.set_num_threads(prev)
    return float(np.median(ts)), float(np.percentile(ts, 95))


# --------------------------------------------------------------------------
# 7. Data card
# --------------------------------------------------------------------------
def write_data_card(path, cfg, stats, checks, warnings_, split, norm, hashes, synthetic):
    ok = sum(c["ok"] for c in checks)
    lines = [
        "# Data card: GTSRB (German Traffic Sign Recognition Benchmark)", "",
        "## Source and use",
        "- Source: official GTSRB benchmark, https://benchmark.ini.rub.de/ (downloaded with `torchvision.datasets.GTSRB`).",
        "- Task: classify a cropped traffic-sign photo into one of 43 classes (project: compact classifier + distillation).",
        "- License: **[FILL IN: confirm the license / terms of use on the benchmark page]**",
        f"- Mode of this run: {'SYNTHETIC random images (code test, not real data)' if synthetic else 'real GTSRB data'}.", "",
        "## Size", f"- Train images: {stats['train_total']}; official test images: {stats['test_total']}; classes: {NUM_CLASSES}.",
        f"- Physical signs (tracks) in train: {stats['tracks']}, about 30 frames each.",
        f"- Original image side length: {stats['original_size_min']} to {stats['original_size_max']} px; all resized to "
        f"{cfg['data']['image_size']}x{cfg['data']['image_size']}.",
        f"- Class imbalance: {stats['class_count_min']} to {stats['class_count_max']} train images per class "
        f"(ratio {stats['imbalance_ratio']:.1f}x), so macro-F1 is reported next to accuracy.", "",
        "## Splits (no leakage)",
        f"- Train/validation split is done by track (whole physical signs), validation fraction {cfg['data']['val_fraction']}, seed {cfg['seed']}.",
        "  A random image split would put near-identical frames of the same sign in both sets and make validation look better than it is.",
        f"- Train {split['train']} images, validation {split['val']} images; the official test set ({stats['test_total']}) is used once at the end.",
        f"- Normalisation uses TRAIN-only per-channel mean {norm['mean']} and std {norm['std']}.", "",
        "## Validation checks", f"- {ok} of {len(checks)} checks passed." + ("" if not warnings_ else " Warnings:"),
        *[f"  - {w}" for w in warnings_], "",
        "## Reproducibility (SHA256 of the processed arrays)",
        *[f"- {k}: `{v}`" for k, v in hashes.items()],
        "- Resizing is done by Pillow, so hashes can differ if a different Pillow version is used.", "",
        "## Known limitations and risks",
        "- German signs only; other countries use different signs, so the model will not generalise as is.",
        "- Strong class imbalance and strong variation in lighting, blur and size.",
        "- Training images come as tracks of near-duplicates, so effective sample size is smaller than the image count.",
        "- No horizontal flips in augmentation: flipping changes the meaning of signs such as turn left / turn right.", "",
        "## Privacy", "- Photos are of road signs; some frames may contain parts of vehicles or road scenes, but no faces or "
        "personal data were identified in the benchmark documentation. **[FILL IN: confirm after reading the dataset page]**", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    quick = a.quick or a.synthetic
    out = HERE / (cfg["output_dir"] + ("_synthetic" if a.synthetic else "_quick" if a.quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(HERE)
    set_seed(cfg["seed"])

    # 1-2 ingest + validate
    Xtr, ytr, gtr, orig_tr, Xte, yte = ingest(cfg, a.quick, a.synthetic)
    checks, warnings_, info, counts = validate(cfg, Xtr, ytr, gtr, orig_tr, Xte, yte, a.synthetic)
    for c in checks:
        print(f"  [{'ok' if c['ok'] else 'WARN'}] {c['check']}: {c['detail']}")
    stats = {"train_total": len(Xtr), "test_total": len(Xte), **info}

    # 3 split by track
    tr_idx, va_idx = split_by_track(ytr, gtr, cfg["data"]["val_fraction"], cfg["seed"])
    if quick and not a.synthetic:  # smoke test: keep a small random subset
        rng = np.random.default_rng(cfg["seed"])
        tr_idx = rng.permutation(tr_idx)[:cfg["quick"]["train"]]
        va_idx = rng.permutation(va_idx)[:cfg["quick"]["val"]]
        Xte, yte = Xte[:cfg["quick"]["test"]], yte[:cfg["quick"]["test"]]
    print(f"Split by track: train {len(tr_idx)}, validation {len(va_idx)}, test {len(Xte)}")

    # 4 normalisation from TRAIN only
    Ttr, Tva, Tte = to_tensor(Xtr[tr_idx]), to_tensor(Xtr[va_idx]), to_tensor(Xte)
    mean = Ttr.mean((0, 2, 3)).view(1, 3, 1, 1)
    std = Ttr.std((0, 2, 3)).view(1, 3, 1, 1)
    norm = {"mean": [round(v, 4) for v in mean.flatten().tolist()], "std": [round(v, 4) for v in std.flatten().tolist()]}
    hashes = {"train_images": sha256_arrays(Xtr[tr_idx], ytr[tr_idx]),
              "validation_images": sha256_arrays(Xtr[va_idx], ytr[va_idx]),
              "test_images": sha256_arrays(Xte, yte)}
    print("Hashes:", json.dumps(hashes, indent=2))

    # 6 train
    print("\nTraining baseline (student architecture, no distillation) ...")
    ytr_t, yva_t = torch.from_numpy(ytr[tr_idx]).long(), torch.from_numpy(ytr[va_idx]).long()
    model, hist, best_val, secs = train_baseline(cfg, Ttr, ytr_t, Tva, yva_t, mean, std, quick)

    # official test set, used once
    pred = predict(model, Tte, mean, std)
    test_acc, test_f1, per_class = macro_f1_report(yte, pred)
    val_acc, val_f1, _ = macro_f1_report(ytr[va_idx], predict(model, Tva, mean, std))
    L = cfg["latency"]
    lat_med, lat_p95 = measure_latency(model, ((Tte[:1] - mean) / std).contiguous(), L["warmup"], L["runs"])
    torch.save({"state": model.state_dict(), "widths": cfg["model"]["widths"], "mean": norm["mean"],
                "std": norm["std"], "image_size": cfg["data"]["image_size"]}, out / "baseline_model.pt")
    size_kb = (out / "baseline_model.pt").stat().st_size / 1024
    n_params = sum(p.numel() for p in model.parameters())

    c = cfg["constraints"]
    metrics = {
        "project": "Compact traffic-sign recognition with knowledge distillation",
        "stage": "baseline = student architecture trained without distillation",
        "mode": "synthetic" if a.synthetic else "quick" if a.quick else "full",
        "model": {"name": "SignNet", "widths": cfg["model"]["widths"], "parameters": n_params,
                  "size_kb": round(size_kb, 1), "latency_ms_median_bs1_1thread": round(lat_med, 3),
                  "latency_ms_p95": round(lat_p95, 3)},
        "validation": {"accuracy": round(val_acc, 4), "macro_f1": round(val_f1, 4)},
        "test": {"accuracy": round(test_acc, 4), "macro_f1": round(test_f1, 4)},
        "targets": {"test_accuracy_at_least": c["min_test_accuracy"], "latency_ms_at_most": c["max_latency_ms"],
                    "size_mb_at_most": c["max_size_mb"]},
        "meets_targets": {"accuracy": test_acc >= c["min_test_accuracy"], "latency": lat_med <= c["max_latency_ms"],
                          "size": size_kb / 1024 <= c["max_size_mb"]},
        "training": {"epochs": len(hist), "seconds": round(secs, 1), "best_val_accuracy": round(best_val, 4),
                     "optimizer": "Adam + cosine schedule", "lr": cfg["train"]["lr"], "batch_size": cfg["train"]["batch_size"],
                     "augmentation": cfg["augment"], "seed": cfg["seed"]},
        "data": {"train_images": int(len(tr_idx)), "validation_images": int(len(va_idx)), "test_images": int(len(Xte)),
                 "split": "by track (no leakage)", "normalisation": norm, "sha256": hashes,
                 "validation_warnings": warnings_},
        "environment": {"torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
                        "cpu_count": os.cpu_count()},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(hist).to_csv(out / "training_history.csv", index=False)
    per_class.to_csv(out / "per_class_metrics.csv", index=False)
    write_data_card(out / "data_card.md", cfg, stats, checks, warnings_,
                    {"train": len(tr_idx), "val": len(va_idx)}, norm, hashes, a.synthetic)
    print(f"\nTest accuracy {test_acc:.4f}, macro-F1 {test_f1:.4f}, {n_params:,} parameters, {size_kb:.0f} KB, "
          f"{lat_med:.2f} ms (batch 1, 1 thread)")
    print("Targets met:", metrics["meets_targets"])
    print(f"Wrote metrics.json, baseline_model.pt, data_card.md, per_class_metrics.csv to {out}")


if __name__ == "__main__":
    main()
