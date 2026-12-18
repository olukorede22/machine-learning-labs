#!/usr/bin/env python
"""Task 5: individual project hardening (GTSRB traffic-sign model).

    python project/harden_project.py            # analysis + fix + before/after (about as long as the Lab 8 training)
    python project/harden_project.py --analysis-only    # only the corruption test and the error-slice analysis (about a minute)

Steps: 1 load the Lab 8 baseline and test set | 2 corruption test (noise, blur, brightness) | 3 error-slice analysis
(class, sign family, brightness, contrast, sharpness, top confusions) | 4 pick the most serious weakness (largest accuracy
gap) | 5 fix: retrain with augmentation / oversampling aimed at that weakness | 6 compare before and after, write the report."""
import argparse
import json
import math
import sys
import time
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import robustlib as R  # noqa: E402
from lab11 import corruption_table, md_table, plot_corruptions, set_seed  # noqa: E402

NUM_CLASSES = 43
NAMES = ["Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60", "Speed limit 70", "Speed limit 80",
         "End of speed limit 80", "Speed limit 100", "Speed limit 120", "No passing", "No passing (vehicles over 3.5 t)",
         "Right-of-way at next intersection", "Priority road", "Yield", "Stop", "No vehicles", "Vehicles over 3.5 t prohibited",
         "No entry", "General caution", "Dangerous curve left", "Dangerous curve right", "Double curve", "Bumpy road",
         "Slippery road", "Road narrows on the right", "Road work", "Traffic signals", "Pedestrians", "Children crossing",
         "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing", "End of all speed and passing limits",
         "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
         "Keep left", "Roundabout mandatory", "End of no passing", "End of no passing (vehicles over 3.5 t)"]
FAMILIES = {"speed limits": [0, 1, 2, 3, 4, 5, 7, 8],
            "other prohibitory": [9, 10, 15, 16, 17],
            "danger (triangles)": [11] + list(range(18, 32)),
            "mandatory (blue)": list(range(33, 41)),
            "other (end-of, priority, yield, stop)": [6, 12, 13, 14, 32, 41, 42]}
FAMILY_OF = {c: f for f, cs in FAMILIES.items() for c in cs}


# --------------------------------------------------------------------------
# model / data (same architecture, split and augmentation as the Lab 8 pipeline)
# --------------------------------------------------------------------------
class SignNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256), num_classes=NUM_CLASSES):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers += [nn.Conv2d(c_in, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, num_classes)

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


class Norm(nn.Module):
    """pixels in [0, 1] -> normalised -> SignNet (so corruptions and attacks work on pixels)."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def split_by_track(ytr, gtr, val_fraction, seed):
    rng = np.random.default_rng(seed)
    val_groups = set()
    for c in range(NUM_CLASSES):
        tracks = np.unique(gtr[ytr == c])
        rng.shuffle(tracks)
        val_groups.update(tracks[:max(1, int(round(len(tracks) * val_fraction)))].tolist())
    is_val = np.array([g in val_groups for g in gtr])
    return np.where(~is_val)[0], np.where(is_val)[0]


def to_tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0


def base_augment(x, aug, g):
    """The Lab 8 augmentation (rotation, shift, zoom, brightness, contrast; never a flip)."""
    B = x.shape[0]
    r = lambda *s: torch.rand(*s, generator=g) * 2 - 1
    ang, sc = r(B) * math.radians(aug["rotation_deg"]), 1 + r(B) * aug["zoom"]
    tx, ty = r(B) * aug["shift"], r(B) * aug["shift"]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), padding_mode="border", align_corners=False)
    bright, contrast = 1 + r(B, 1, 1, 1) * aug["brightness"], 1 + r(B, 1, 1, 1) * aug["contrast"]
    m = x.mean((1, 2, 3), keepdim=True)
    return (((x - m) * contrast + m) * bright).clamp(0, 1)


def targeted_augment(x, recipe, fx, g):
    """Extra corruption aimed at the weakness, applied to a random share (aug_prob) of the batch."""
    kind = recipe.get("aug")
    if not kind:
        return x
    sel = torch.rand(x.shape[0], generator=g) < fx["aug_prob"]
    if not sel.any():
        return x
    xs, u = x[sel], lambda lo, hi, *s: lo + (hi - lo) * torch.rand(*s, generator=g)
    n = xs.shape[0]
    kinds = ["noise", "blur", "dark", "bright", "contrast"] if kind == "mixed" else [kind]
    k = kinds[int(torch.randint(len(kinds), (1,), generator=g))] if kind == "mixed" else kind
    if k == "noise":
        xs = (xs + u(0, fx["noise_max"], n, 1, 1, 1) * torch.randn(xs.shape, generator=g)).clamp(0, 1)
    elif k == "blur":
        xs = R.gaussian_blur(xs, float(u(0.3, fx["blur_max"], 1)))
    elif k == "dark":
        xs = (xs * u(*fx["dark_range"], n, 1, 1, 1)).clamp(0, 1)
    elif k == "bright":
        xs = (xs * u(*fx["bright_range"], n, 1, 1, 1)).clamp(0, 1)
    elif k == "contrast":
        m = xs.mean((1, 2, 3), keepdim=True)
        xs = ((xs - m) * u(*fx["contrast_range"], n, 1, 1, 1) + m).clamp(0, 1)
    out = x.clone()
    out[sel] = xs
    return out


def train_model(cfg8, fx, recipe, Ttr, ytr, Tva, yva, mean, std, epochs, seed):
    t, aug = cfg8["train"], cfg8["augment"]
    set_seed(seed)
    model = Norm(SignNet(tuple(cfg8["model"]["widths"])), mean, std)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator().manual_seed(seed)
    pool = torch.arange(len(Ttr))
    if recipe.get("oversample"):                         # extra copies of the images of the weak classes
        weak = torch.isin(ytr, torch.tensor(recipe["oversample"]))
        pool = torch.cat([pool] + [pool[weak]] * (fx["oversample"] - 1))
    best, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        perm, total, t0 = pool[torch.randperm(len(pool), generator=g)], 0.0, time.perf_counter()
        for i in range(0, len(perm), t["batch_size"]):
            idx = perm[i:i + t["batch_size"]]
            x = targeted_augment(base_augment(Ttr[idx], aug, g), recipe, fx, g)
            loss = F.cross_entropy(model(x), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        va = R.accuracy(model, Tva, yva)
        print(f"  epoch {ep}/{epochs}  loss {total / len(perm):.4f}  val_acc {va:.4f}  ({time.perf_counter() - t0:.0f}s)")
        if va > best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval()


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def image_features(T):
    """Per-image brightness, contrast and sharpness (variance of the Laplacian; blurry or small-original images score low)."""
    gray = (0.299 * T[:, 0] + 0.587 * T[:, 1] + 0.114 * T[:, 2]).unsqueeze(1)
    lap = F.conv2d(gray, torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]]).view(1, 1, 3, 3))
    return {"brightness": gray.mean((1, 2, 3)).numpy(), "contrast": gray.std((1, 2, 3)).numpy(),
            "sharpness": lap.var((1, 2, 3)).numpy()}


def slice_table(y, pred, feats, bins, min_n, min_n_class):
    ok = pred == y
    overall = ok.mean()
    rows = []

    def add(kind, name, mask, key, mn):
        n = int(mask.sum())
        if n == 0:
            return
        acc = float(ok[mask].mean())
        rows.append({"slice_type": kind, "slice": name, "key": key, "n": n, "accuracy": acc, "errors": int((~ok[mask]).sum()),
                     "gap": float(overall - acc), "excess_errors": float((~ok[mask]).sum() - n * (1 - overall)),
                     "candidate": n >= mn})

    for fam, cs in FAMILIES.items():
        add("sign family", fam, np.isin(y, cs), f"family:{fam}", min_n)
    for c in range(NUM_CLASSES):
        add("class", f"{c} {NAMES[c]}", y == c, f"class:{c}", min_n_class)
    labels = {"brightness": ("darkest", "brightest"), "contrast": ("lowest", "highest"), "sharpness": ("blurriest", "sharpest")}
    for f, v in feats.items():
        edges = np.quantile(v, np.linspace(0, 1, bins + 1))
        for b in range(bins):
            m = (v >= edges[b]) & ((v <= edges[b + 1]) if b == bins - 1 else (v < edges[b + 1]))
            tag = f" ({labels[f][0]})" if b == 0 else f" ({labels[f][1]})" if b == bins - 1 else ""
            add(f, f"{f} Q{b + 1}{tag}", m, f"{f}_Q{b + 1}", min_n)
    return pd.DataFrame(rows)


def top_confusions(y, pred, k=10):
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    np.add.at(cm, (y, pred), 1)
    np.fill_diagonal(cm, 0)
    flat = np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:k], cm.shape))[0]
    return pd.DataFrame([{"true": f"{a} {NAMES[a]}", "predicted": f"{b} {NAMES[b]}", "count": int(cm[a, b]),
                          "same_family": FAMILY_OF.get(a) == FAMILY_OF.get(b)} for a, b in flat if cm[a, b] > 0])


def candidates(clean, corr, sl, fx):
    """All possible weaknesses with their accuracy gap: the worst manual level of each corruption + the slices."""
    c = []
    d = corr[corr.corruption == "gaussian_noise"]
    c.append(("noise", f"Gaussian noise sigma {d.severity.max():g}", float(d[d.severity == d.severity.max()].accuracy.iloc[0])))
    d = corr[corr.corruption == "blur"]
    c.append(("blur", f"blur radius {d.severity.max():g}", float(d[d.severity == d.severity.max()].accuracy.iloc[0])))
    d = corr[corr.corruption == "brightness"]
    c.append(("dark", f"brightness x{d.severity.min():g} (dark)", float(d[d.severity == d.severity.min()].accuracy.iloc[0])))
    c.append(("bright", f"brightness x{d.severity.max():g} (bright)", float(d[d.severity == d.severity.max()].accuracy.iloc[0])))
    rows = [{"key": k, "weakness": n, "kind": "corruption", "accuracy": a, "gap": clean - a, "n": np.nan} for k, n, a in c]
    for _, r in sl[sl.candidate].iterrows():
        rows.append({"key": r.key, "weakness": f"slice: {r.slice}", "kind": "slice", "accuracy": r.accuracy, "gap": r.gap, "n": r.n})
    return pd.DataFrame(rows).sort_values("gap", ascending=False).reset_index(drop=True)


def make_recipe(key):
    """Weakness -> training change."""
    if key in ("noise", "blur", "dark", "bright"):
        return {"aug": key, "text": f"extra '{key}' augmentation on a random half of every batch"}
    if key.startswith(("brightness_Q", "sharpness_Q", "contrast_Q")):
        f, q = key.split("_Q")
        aug = {"brightness": {"1": "dark", "4": "bright"}, "sharpness": {"1": "blur"}, "contrast": {"1": "contrast"}}[f].get(q, "mixed")
        return {"aug": aug, "text": f"'{aug}' augmentation aimed at the {f} slice {key}"}
    if key.startswith("class:"):
        c = int(key.split(":")[1])
        return {"oversample": [c], "aug": None, "text": f"oversampling of class {c} ({NAMES[c]})"}
    if key.startswith("family:"):
        cs = FAMILIES[key.split(":", 1)[1]]
        return {"oversample": cs, "aug": None, "text": f"oversampling of the sign family '{key.split(':', 1)[1]}'"}
    return {"aug": "mixed", "text": "mixed corruption augmentation"}


def weak_metric(key, corr, sl):
    """Accuracy of a model on the chosen weakness (used before and after)."""
    if key in ("noise", "blur", "dark", "bright"):
        k, f = {"noise": ("gaussian_noise", max), "blur": ("blur", max), "dark": ("brightness", min), "bright": ("brightness", max)}[key]
        d = corr[corr.corruption == k]
        return float(d[d.severity == f(d.severity)].accuracy.iloc[0])
    return float(sl[sl.key == key].accuracy.iloc[0])


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--analysis-only", action="store_true")
    ap.add_argument("--epochs", type=int, help="override the number of epochs of the hardened model")
    ap.add_argument("--cache", help="GTSRB cache npz written by the Lab 8 pipeline")
    ap.add_argument("--weights", help="baseline_model.pt of the Lab 8 pipeline")
    ap.add_argument("--lab8-config", help="config.yaml of the Lab 8 pipeline")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    P = lambda p: (HERE / p).resolve()
    cfg8 = yaml.safe_load(open(a.lab8_config or P(cfg["paths"]["lab8_config"]), encoding="utf-8"))
    cache, wpath = Path(a.cache) if a.cache else P(cfg["paths"]["cache"]), Path(a.weights) if a.weights else P(cfg["paths"]["weights"])
    for f, what in ((cache, "the GTSRB cache (run the Lab 8 project pipeline first)"), (wpath, "the Lab 8 baseline model")):
        if not f.exists():
            raise SystemExit(f"Missing {what}: {f}\nPass --cache / --weights, or fix the paths in project/config.yaml")
    out = HERE / cfg["output_dir"]
    out.mkdir(exist_ok=True)
    seed, fx = cfg["seed"], cfg["fix"]
    set_seed(seed)

    z = np.load(cache, allow_pickle=False)
    Xtr, ytr, gtr, Xte, yte = z["Xtr"], z["ytr"], z["gtr"], z["Xte"], z["yte"]
    ck = torch.load(wpath, map_location="cpu", weights_only=True)
    mean, std = torch.tensor(ck["mean"]).view(1, 3, 1, 1), torch.tensor(ck["std"]).view(1, 3, 1, 1)
    base = Norm(SignNet(tuple(ck["widths"])), mean, std)
    base.net.load_state_dict(ck["state"])
    base.eval()
    Tte, Yte = to_tensor(Xte), torch.from_numpy(yte).long()
    clean = R.accuracy(base, Tte, Yte)
    print(f"Baseline: {len(Tte)} test images, clean accuracy {clean:.4f}")

    # 2 corruption test
    corr = corruption_table(base, Tte, Yte, cfg)
    plot_corruptions({"baseline": corr}, out / "corruptions_baseline.png", "GTSRB project model: accuracy vs corruption severity")
    corr.to_csv(out / "corruptions_baseline.csv", index=False)
    print("\nCorruption test (baseline):\n", corr.to_string(index=False))

    # 3 error slices
    pred = R.predict(base, Tte).numpy()
    sc = cfg["slices"]
    sl = slice_table(yte, pred, image_features(Tte), sc["quantile_bins"], sc["min_n"], sc["min_n_class"])
    sl.drop(columns="key").sort_values("gap", ascending=False).to_csv(out / "slices_baseline.csv", index=False)
    conf = top_confusions(yte, pred)
    conf.to_csv(out / "top_confusions_baseline.csv", index=False)
    show = sl[sl.candidate].sort_values("gap", ascending=False).head(12)
    print("\nWorst slices (n above the minimum):\n", show[["slice_type", "slice", "n", "accuracy", "gap", "excess_errors"]].to_string(index=False))
    print("\nTop confusions:\n", conf.to_string(index=False))

    # 4 weakness
    cand = candidates(clean, corr, sl, fx)
    cand.to_csv(out / "weakness_candidates.csv", index=False)
    key = fx["target"] if fx["target"] != "auto" else cand.iloc[0].key
    row = cand[cand.key == key]
    if row.empty:
        raise SystemExit(f"fix.target '{key}' is not a known candidate (see results/weakness_candidates.csv)")
    row = row.iloc[0]
    recipe = make_recipe(key)
    print(f"\nMost serious weakness: {row.weakness} (accuracy {row.accuracy:.4f}, gap {row.gap * 100:.1f} points).")
    print(f"Fix: {recipe['text']}")
    if a.analysis_only:
        return

    # 5 fix = retrain with the same recipe plus the targeted change
    epochs = a.epochs or cfg8["train"]["epochs"]
    tr_idx, va_idx = split_by_track(ytr, gtr, cfg8["data"]["val_fraction"], cfg8["seed"])
    Ttr, Tva = to_tensor(Xtr[tr_idx]), to_tensor(Xtr[va_idx])
    ytr_t, yva_t = torch.from_numpy(ytr[tr_idx]).long(), torch.from_numpy(ytr[va_idx]).long()
    print(f"\nTraining the hardened model ({epochs} epochs, {len(Ttr)} training images) ...")
    t0 = time.perf_counter()
    hard = train_model(cfg8, fx, recipe, Ttr, ytr_t, Tva, yva_t, mean, std, epochs, cfg8["seed"])
    secs = time.perf_counter() - t0
    torch.save({"state": hard.net.state_dict(), "widths": ck["widths"], "mean": ck["mean"], "std": ck["std"],
                "image_size": ck.get("image_size", 32), "fix": recipe["text"]}, out / "hardened_model.pt")

    # 6 before / after
    clean2 = R.accuracy(hard, Tte, Yte)
    corr2 = corruption_table(hard, Tte, Yte, cfg)
    pred2 = R.predict(hard, Tte).numpy()
    sl2 = slice_table(yte, pred2, image_features(Tte), sc["quantile_bins"], sc["min_n"], sc["min_n_class"])
    w1, w2 = weak_metric(key, corr, sl), weak_metric(key, corr2, sl2)
    plot_corruptions({"before (baseline)": corr, "after (hardened)": corr2}, out / "corruptions_before_after.png",
                     f"GTSRB project model: before vs after the fix ({recipe['text']})")
    cmp_c = corr.merge(corr2, on=["corruption", "severity"], suffixes=("_before", "_after"))[["corruption", "severity", "accuracy_before", "accuracy_after"]]
    cmp_c["change"] = cmp_c.accuracy_after - cmp_c.accuracy_before
    cmp_s = sl[["slice_type", "slice", "n", "accuracy"]].merge(sl2[["slice", "accuracy"]], on="slice", suffixes=("_before", "_after"))
    cmp_s["change"] = cmp_s.accuracy_after - cmp_s.accuracy_before
    cmp_c.to_csv(out / "corruptions_before_after.csv", index=False)
    cmp_s.sort_values("accuracy_before").to_csv(out / "slices_before_after.csv", index=False)
    gain, loss = w2 - w1, clean - clean2
    ok = gain >= fx["accept_min_gain"] and loss <= fx["accept_max_clean_loss"]
    verdict = (f"The fix is **{'successful' if ok else 'not successful'}** by the rule in config.yaml "
               f"(weak metric +{fx['accept_min_gain'] * 100:.0f} points or more, clean accuracy at most {fx['accept_max_clean_loss'] * 100:.0f} point lower): "
               f"weak metric {w1:.4f} -> {w2:.4f} ({gain * 100:+.2f} points), clean {clean:.4f} -> {clean2:.4f} ({-loss * 100:+.2f} points).")
    print("\n" + verdict)

    base_m = json.loads(P(cfg["paths"]["metrics"]).read_text()) if P(cfg["paths"]["metrics"]).exists() else {}
    worst_before = sl[sl.candidate].sort_values("gap", ascending=False).head(8)
    md = [f"# Project hardening report (GTSRB traffic-sign model)\n",
          f"Model: Lab 8 baseline `SignNet` (widths {ck['widths']}), test set {len(Tte)} images; clean accuracy **{clean:.4f}**.\n",
          "## 1. Corruption test (before the fix)\n", md_table(corr), "\n![corruptions](corruptions_baseline.png)\n",
          "## 2. Error-slice analysis (before the fix)\n",
          "Slices: sign family, single class, and image quartiles of brightness, contrast and sharpness (variance of the Laplacian; "
          "small originals that were upscaled to 32x32 are blurry and score low). `gap` = overall accuracy minus slice accuracy; "
          "`excess_errors` = errors above what the overall error rate would predict for that many images.\n",
          md_table(worst_before[["slice_type", "slice", "n", "accuracy", "gap", "excess_errors"]]),
          "\nMost frequent confusions:\n", md_table(conf), "\n## 3. Most serious weakness\n",
          md_table(cand.head(8)[["weakness", "kind", "accuracy", "gap"]]),
          f"\nChosen (largest accuracy gap): **{row.weakness}** - accuracy {row.accuracy:.4f}, {row.gap * 100:.1f} points below clean.\n",
          f"## 4. Fix\n\nRetrain from scratch with the Lab 8 recipe ({epochs} epochs, same seed, same split) plus: **{recipe['text']}** "
          f"(corruption share {fx['aug_prob']}, oversampling x{fx['oversample']}). Training time {secs:.0f} s.\n",
          "## 5. Before and after\n", md_table(cmp_c), "\n![before-after](corruptions_before_after.png)\n",
          f"\nWeak metric ({row.weakness}): {w1:.4f} -> **{w2:.4f}**; clean accuracy {clean:.4f} -> **{clean2:.4f}**.\n", verdict,
          "\nSlice accuracies before and after (worst 15 before):\n",
          md_table(cmp_s.sort_values("accuracy_before").head(15)[["slice_type", "slice", "n", "accuracy_before", "accuracy_after", "change"]]),
          "\n## Caveats\n\n- One training run per model (seed fixed): differences below about 0.5 points are within run-to-run noise.\n"
          "- The corruptions are synthetic; real fog, rain, motion blur or lens dirt were not tested.\n"
          "- The test set was used for choosing the weakness and for the final comparison; the fix itself was trained and model-selected on the training/validation split only."]
    (out / "hardening_report.md").write_text("\n".join(md), encoding="utf-8")
    summary = {"model": "GTSRB SignNet", "test_images": int(len(Tte)),
               "weakness": {"key": key, "name": row.weakness, "description": f"{row.gap * 100:.1f} points below clean accuracy"},
               "fix": {"description": recipe["text"], "epochs": epochs, "successful": bool(ok)},
               "before": {"clean_accuracy": clean, "weak_metric": w1}, "after": {"clean_accuracy": clean2, "weak_metric": w2},
               "baseline_metrics": base_m.get("test", {})}
    (out / "hardening_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote hardening_report.md, hardening_summary.json, tables and plots to {out}")


if __name__ == "__main__":
    main()
