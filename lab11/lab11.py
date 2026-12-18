#!/usr/bin/env python
"""Lab 11: Robust, secure and responsible AI.

    python lab11.py                 # tasks 1-4 (about 10 minutes on a laptop CPU)
    python lab11.py --tasks 1 2     # only some tasks:  1 corruptions | 2 FGSM + adversarial training | 3 fairness | 4 model card
    python lab11.py --quick         # smoke test (small subsets, 1 epoch)

Task 5 (project hardening, GTSRB model) is in project/harden_project.py.
Results are written to results/ (tables as .csv and .md, plots as .png, numbers as .json)."""
import argparse
import io
import json
import platform
import random
import sys
import time
import urllib.request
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robustlib as R  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("-" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_table(res, name, df, notes=(), title=None):
    df.to_csv(res / f"{name}.csv", index=False)
    text = f"## {title or name}\n\n{md_table(df)}\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    (res / f"{name}.md").write_text(text, encoding="utf-8")
    print(f"\n== {title or name} ==\n{df.to_string(index=False)}")
    for n in notes:
        print("  *", n)


def save_json(res, name, obj):
    (res / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------
# model (same layers as Lab 6 / 8 / 10) working on PIXELS in [0, 1]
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


class PixelNet(nn.Module):
    """Takes pixels in [0, 1] and normalises inside, so that corruptions and attacks (which are defined on
    pixels) and the clip to [0, 1] are exact."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def load_fashion(cfg, quick):
    from torchvision import datasets
    d = cfg["data"]
    root = (HERE / d["root"]).resolve() if not Path(d["root"]).is_absolute() else Path(d["root"])
    tr = datasets.FashionMNIST(str(root), train=True, download=True)
    te = datasets.FashionMNIST(str(root), train=False, download=True)
    X, Y = (tr.data.float() / 255.0).unsqueeze(1), tr.targets.clone()
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(cfg["seed"]))   # same split as Lab 8
    va, trn = perm[: d["val_size"]], perm[d["val_size"]:]
    data = {"train": (X[trn], Y[trn]), "val": (X[va], Y[va]),
            "test": ((te.data.float() / 255.0).unsqueeze(1), te.targets.clone())}
    if quick:
        q = cfg["quick"]
        data["train"] = tuple(t[: q["train_subset"]] for t in data["train"])
        data["val"] = tuple(t[:1000] for t in data["val"])
        data["test"] = tuple(t[: q["test_subset"]] for t in data["test"])
    return data


def train_model(model, data, epochs, lr, bs, seed, name, adv_eps=None):
    """Adam training. With adv_eps: each batch = first half clean + second half FGSM examples (50% / 50%),
    generated against the current model, one loss over the whole batch."""
    set_seed(seed)
    Xtr, Ytr = data["train"]
    Xva, Yva = data["val"]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    n = len(Xtr)
    for ep in range(1, epochs + 1):
        model.train()
        perm, total, t0 = torch.randperm(n, generator=g), 0.0, time.perf_counter()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x, y = Xtr[idx], Ytr[idx]
            if adv_eps:
                h = len(x) // 2
                xa = R.fgsm(model, x[h:], y[h:], adv_eps)       # gradient of the loss w.r.t. the input
                x = torch.cat([x[:h], xa])
                y = torch.cat([y[:h], y[h:]])
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        extra = ""
        if adv_eps:
            extra = f"  val FGSM@{adv_eps}: {R.attack_accuracy(model, Xva, Yva, adv_eps):.4f}"
        print(f"  [{name}] epoch {ep}/{epochs}  loss {total / n:.4f}  val_acc {R.accuracy(model, Xva, Yva):.4f}{extra}"
              f"  ({time.perf_counter() - t0:.0f}s)")
    return model.eval()


def save_model(model, path, c1=16, c2=32):
    torch.save({"state": model.net.state_dict(), "c1": c1, "c2": c2}, path)


def load_model(path, cfg):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = SmallCNN(ck["c1"], ck["c2"])
    net.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith(("quant.", "dequant."))})
    return PixelNet(net, cfg["data"]["mean"], cfg["data"]["std"]).eval()


def get_baseline(cfg, data, args):
    """Lab 8 baseline if available (same file as Lab 10), otherwise train it with the Lab 8 recipe."""
    wp = Path(args.weights) if args.weights else (HERE / cfg["baseline"]["weights"]).resolve()
    if wp.exists() and not args.quick:
        print(f"Loading baseline weights {wp}")
        return load_model(wp, cfg), str(wp)
    b = cfg["baseline"]
    mdir = HERE / cfg["model_dir"]
    mdir.mkdir(exist_ok=True)
    f = mdir / ("baseline_quick.pt" if args.quick else "baseline_lab11.pt")
    if f.exists():
        return load_model(f, cfg), str(f)
    print(f"Lab 8 weights not found ({wp}); training the baseline with the Lab 8 recipe ...")
    set_seed(cfg["seed"])
    m = PixelNet(SmallCNN(16, 32), cfg["data"]["mean"], cfg["data"]["std"])
    epochs = cfg["quick"]["epochs"] if args.quick else b["epochs"]
    m = train_model(m, data, epochs, b["lr"], b["batch_size"], cfg["seed"], "baseline")
    save_model(m, f)
    return m, str(f)


# --------------------------------------------------------------------------
# Task 1: corrupted test data
# --------------------------------------------------------------------------
def corruption_table(model, X, Y, cfg):
    """Accuracy of `model` on the test set for every corruption and severity of the manual."""
    c, rows = cfg["corruptions"], []
    for s in c["noise_sigma"]:
        accs = []
        for rep in range(c["noise_repeats"] if s > 0 else 1):
            gen = torch.Generator().manual_seed(1000 + rep)
            accs.append(R.accuracy(model, R.add_noise(X, s, gen), Y))
        rows.append({"corruption": "gaussian_noise", "severity": s, "accuracy": float(np.mean(accs)),
                     "std": float(np.std(accs))})
    for r in c["blur_radius"]:
        rows.append({"corruption": "blur", "severity": r, "accuracy": R.accuracy(model, R.gaussian_blur(X, r), Y), "std": 0.0})
    for f in c["brightness"]:
        rows.append({"corruption": "brightness", "severity": f, "accuracy": R.accuracy(model, R.brightness(X, f), Y), "std": 0.0})
    return pd.DataFrame(rows)


def plot_corruptions(tables, path, title):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (kind, xl) in zip(axes, [("gaussian_noise", "noise sigma"), ("blur", "blur radius (sigma, px)"),
                                      ("brightness", "brightness factor")]):
        for name, df in tables.items():
            d = df[df.corruption == kind]
            ax.errorbar(d.severity, d.accuracy, yerr=d["std"], marker="o", capsize=3, label=name)
        ax.set_xlabel(xl)
        ax.set_ylim(0, 1)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("test accuracy")
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def task1(cfg, ctx):
    res = ctx["res"]
    model, (X, Y) = ctx["baseline"], ctx["data"]["test"]
    df = corruption_table(model, X, Y, cfg)
    clean = float(df[(df.corruption == "gaussian_noise") & (df.severity == 0)].accuracy.iloc[0])
    notes = [f"Clean test accuracy {clean:.4f} (the severity-0 / factor-1.0 rows equal it)."]
    for kind, label in [("gaussian_noise", "noise"), ("blur", "blur"), ("brightness", "brightness")]:
        d = df[df.corruption == kind]
        w = d.loc[d.accuracy.idxmin()]
        notes.append(f"Worst {label} setting: severity {w.severity:g} -> accuracy {w.accuracy:.4f} "
                     f"({(clean - w.accuracy) * 100:.1f} points below clean).")
    save_table(res, "task1_corruptions", df, notes, "Task 1 - accuracy under corruptions (baseline CNN, 10,000 test images)")
    plot_corruptions({"baseline": df}, res / "task1_corruptions.png", "Task 1: accuracy vs corruption severity (baseline)")
    ctx["corr_baseline"] = df
    save_json(res, "task1_summary", {"clean_accuracy": clean, "table": df.to_dict("records"), "notes": notes})


# --------------------------------------------------------------------------
# Task 2: FGSM attack and adversarial training
# --------------------------------------------------------------------------
def task2(cfg, ctx):
    res, data = ctx["res"], ctx["data"]
    X, Y = data["test"]
    a, f = cfg["adv"], cfg["fgsm"]
    quick = ctx["quick"]
    mdir = HERE / cfg["model_dir"]
    mdir.mkdir(exist_ok=True)
    models = {"baseline": ctx["baseline"]}
    for eps in [a["train_eps"]] + list(a.get("extra_train_eps", [])):
        name = f"adv_eps{eps:g}"
        path = mdir / (name + ("_quick" if quick else "") + ".pt")
        if path.exists():
            print(f"Loading {path}")
            models[name] = load_model(path, cfg)
            continue
        print(f"\nAdversarial training, FGSM eps = {eps} (50% clean + 50% adversarial per batch) ...")
        set_seed(cfg["seed"])
        m = PixelNet(SmallCNN(16, 32), cfg["data"]["mean"], cfg["data"]["std"])
        m = train_model(m, data, cfg["quick"]["epochs"] if quick else a["epochs"], cfg["baseline"]["lr"],
                        cfg["baseline"]["batch_size"], cfg["seed"], name, adv_eps=eps)
        save_model(m, path)
        models[name] = m
    main = f"adv_eps{a['train_eps']:g}"

    # FGSM accuracy for every epsilon
    rows = []
    for eps in f["eps"]:
        row = {"epsilon": eps}
        for name, m in models.items():
            row[name] = R.attack_accuracy(m, X, Y, eps) if eps > 0 else R.accuracy(m, X, Y)
        rows.append(row)
    df = pd.DataFrame(rows)
    b0, bl = df.iloc[0]["baseline"], df.iloc[-1]
    notes = [f"Baseline: {b0:.4f} clean -> {bl['baseline']:.4f} at epsilon {bl.epsilon:g} (an epsilon of 0.1 changes each pixel by at most 10% of the range).",
             f"Adversarially trained (eps {a['train_eps']:g}): {df.iloc[0][main]:.4f} clean -> {bl[main]:.4f} at epsilon {bl.epsilon:g}."]
    save_table(res, "task2_fgsm", df, notes, "Task 2 - accuracy under FGSM, by epsilon")

    # trade-off table, with a stronger attack (PGD) as a sanity check
    trade = []
    for name, m in models.items():
        row = {"model": name, "train_eps": 0.0 if name == "baseline" else float(name.replace("adv_eps", "")),
               "clean_acc": R.accuracy(m, X, Y)}
        for e in f["eps"]:
            if e in (0.03, 0.05, 0.1) or e == a["train_eps"]:
                row[f"FGSM@{e:g}"] = R.attack_accuracy(m, X, Y, e)
        if 0.03 not in f["eps"]:
            row["FGSM@0.03"] = R.attack_accuracy(m, X, Y, 0.03)
        for e in f["pgd_eps"]:
            row[f"PGD{f['pgd_steps']}@{e:g}"] = R.attack_accuracy(m, X, Y, e, kind="pgd", steps=f["pgd_steps"])
        trade.append(row)
    tdf = pd.DataFrame(trade).sort_values("train_eps").reset_index(drop=True)
    tdf = tdf[["model", "train_eps", "clean_acc"] + sorted([c for c in tdf.columns if c not in ("model", "train_eps", "clean_acc")])]
    b, m_ = tdf[tdf.model == "baseline"].iloc[0], tdf[tdf.model == main].iloc[0]
    k = "FGSM@0.03"
    pk = f"PGD{f['pgd_steps']}@0.03"
    tn = [f"Adversarial training (eps {a['train_eps']:g}) changes clean accuracy by {(m_.clean_acc - b.clean_acc) * 100:+.2f} points "
          f"and FGSM@0.03 accuracy by {(m_[k] - b[k]) * 100:+.2f} points ({b[k]:.4f} -> {m_[k]:.4f}).",
          f"Under the stronger PGD-{f['pgd_steps']} attack at eps 0.03 the adversarially trained model keeps {m_[pk]:.4f} "
          f"(baseline {b[pk]:.4f}). If this were close to 0 while FGSM looked good, the defence would only hide the gradient."]
    save_table(res, "task2_tradeoff", tdf, tn, "Task 2 - clean vs robust accuracy trade-off")

    # plots
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
    for name in models:
        ax[0].plot(df.epsilon, df[name], marker="o", label=name)
    ax[0].set(xlabel="FGSM epsilon", ylabel="test accuracy", ylim=(0, 1), title="Accuracy under FGSM")
    ax[0].grid(alpha=.3)
    ax[0].legend()
    ax[1].scatter(tdf.clean_acc, tdf[k], s=60)
    for _, r in tdf.iterrows():
        ax[1].annotate(r.model, (r.clean_acc, r[k]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax[1].set(xlabel="clean test accuracy", ylabel="accuracy under FGSM eps 0.03", title="Clean vs robust accuracy")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(res / "task2_fgsm.png", dpi=140)
    plt.close(fig)

    # the adversarially trained model under the task 1 corruptions (is robustness to FGSM also robustness to noise?)
    cdf = corruption_table(models[main], X, Y, cfg)
    save_table(res, "task2_corruptions_adv", cdf, [], f"Task 2 (extra) - corruptions for {main}")
    base = ctx.get("corr_baseline", corruption_table(models["baseline"], X, Y, cfg))
    plot_corruptions({"baseline": base, main: cdf}, res / "task2_corruptions_adv_vs_baseline.png",
                     "Corruption curves: baseline vs adversarially trained")
    save_json(res, "task2_summary", {"main_model": main, "train_eps": a["train_eps"], "fgsm": df.to_dict("records"),
                                     "tradeoff": tdf.to_dict("records"), "notes": notes + tn})


# --------------------------------------------------------------------------
# Task 3: fairness on the Adult dataset
# --------------------------------------------------------------------------
ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
              "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "class"]
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"


def make_synthetic_adult(n=6000, seed=0):
    """Stand-in with the same columns, ONLY to test the code when the real data cannot be downloaded."""
    g = np.random.default_rng(seed)
    sex = g.choice(["Male", "Female"], n, p=[.67, .33])
    race = g.choice(["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"], n, p=[.85, .09, .03, .01, .02])
    age, edu = g.integers(17, 80, n), g.integers(4, 16, n)
    hours = np.clip(g.normal(40, 10, n), 5, 90).round()
    z = 0.04 * (age - 40) + 0.35 * (edu - 10) + 0.03 * (hours - 40) + 0.9 * (sex == "Male") + 0.3 * (race == "White") - 1.6
    y = g.random(n) < 1 / (1 + np.exp(-z))
    return pd.DataFrame({"age": age, "workclass": g.choice(["Private", "Self-emp", "Gov"], n), "fnlwgt": g.integers(1e4, 4e5, n),
                         "education": edu.astype(str), "education-num": edu,
                         "marital-status": np.where(sex == "Male", "Married-civ-spouse", g.choice(["Married-civ-spouse", "Never-married"], n)),
                         "occupation": g.choice(["Sales", "Tech", "Craft", "Other"], n),
                         "relationship": np.where((sex == "Male") & (g.random(n) < .6), "Husband", "Not-in-family"),
                         "race": race, "sex": sex, "capital-gain": (g.random(n) < .08) * g.integers(1, 20000, n),
                         "capital-loss": 0, "hours-per-week": hours, "native-country": "United-States",
                         "class": np.where(y, ">50K", "<=50K")})


def load_adult(cfg, args):
    cache = HERE / "data" / "adult.csv"
    if args.synthetic_adult:
        print("!! SYNTHETIC stand-in for Adult (code test only) !!")
        return make_synthetic_adult(), "SYNTHETIC (code test only)"
    if args.adult_csv:
        df, src = pd.read_csv(args.adult_csv), f"file {args.adult_csv}"
    elif cache.exists():
        df, src = pd.read_csv(cache), f"cache {cache}"
    else:
        df, src = None, ""
        try:
            from sklearn.datasets import fetch_openml
            print("Downloading Adult (OpenML, version 2) ...")
            df, src = fetch_openml("adult", version=2, as_frame=True, data_home=str(HERE / "data" / "openml")).frame, "OpenML adult v2"
        except Exception as e:
            print(f"  OpenML failed ({type(e).__name__}); trying the UCI repository ...")
        if df is None:
            parts = []
            for fn, skip in (("adult.data", 0), ("adult.test", 1)):
                with urllib.request.urlopen(UCI + fn, timeout=60) as r:
                    parts.append(pd.read_csv(io.BytesIO(r.read()), header=None, names=ADULT_COLS, skiprows=skip,
                                             skipinitialspace=True, na_values="?"))
            df, src = pd.concat(parts, ignore_index=True), "UCI adult.data + adult.test"
        cache.parent.mkdir(exist_ok=True)
        df.to_csv(cache, index=False)
    df.columns = [str(c).strip().replace("_", "-").lower() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype) == "category":
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v).replace("?", np.nan)
    return df, src


def group_metrics(y, p, g, min_n):
    rows = []
    for grp in sorted(pd.unique(g)):
        m = g == grp
        yy, pp = y[m], p[m]
        rows.append({"group": grp, "n": int(m.sum()), "actual_positive_rate": float(yy.mean()), "accuracy": float((yy == pp).mean()),
                     "positive_rate": float(pp.mean()), "TPR": float(pp[yy == 1].mean()) if (yy == 1).any() else np.nan,
                     "FPR": float(pp[yy == 0].mean()) if (yy == 0).any() else np.nan})
    return pd.DataFrame(rows)


def fairness_gaps(gm, min_n):
    """Demographic parity difference = max positive rate - min positive rate;
    equalized odds difference = max(TPR difference, FPR difference). Groups with n < min_n are ignored."""
    d = gm[gm.n >= min_n]
    return (float(d.positive_rate.max() - d.positive_rate.min()),
            float(max(d.TPR.max() - d.TPR.min(), d.FPR.max() - d.FPR.min())))


def bootstrap_gaps(y, p, g, min_n, reps, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        out.append(fairness_gaps(group_metrics(y[i], p[i], g[i], min_n), min_n))
    out = np.array(out)
    return np.percentile(out, [2.5, 97.5], axis=0)       # 2 x 2: rows = low/high, columns = DPD/EOD


def reweigh(y, a):
    """Kamiran & Calders reweighing: w(a, y) = P(a) P(y) / P(a, y). Each (group, label) cell gets the weight
    that makes group and label statistically independent in the weighted training data."""
    w = np.ones(len(y))
    for grp in np.unique(a):
        for lab in (0, 1):
            m = (a == grp) & (y == lab)
            if m.any():
                w[m] = (a == grp).mean() * (y == lab).mean() / m.mean()
    return w


def task3(cfg, ctx, args):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    res, fc, seed = ctx["res"], cfg["fairness"], cfg["seed"]
    df, src = load_adult(cfg, args)
    for need in ("sex", "race", "class"):
        if need not in df.columns:
            raise SystemExit(f"Adult data has no column '{need}' (columns: {list(df.columns)})")
    y = (df["class"].astype(str).str.strip().str.rstrip(".") == ">50K").astype(int).values
    sex, race = df["sex"].astype(str).values, df["race"].astype(str).values
    drop = set(fc["drop_features"]) | {"sex", "race", "class"}        # sensitive attributes are NOT model inputs
    feats = df.drop(columns=[c for c in df.columns if c in drop])
    for c in feats.columns:
        if feats[c].dtype == object or str(feats[c].dtype) == "category":
            feats[c] = feats[c].astype(object).where(feats[c].notna(), "Unknown").astype(str)
    num = [c for c in feats.columns if pd.api.types.is_numeric_dtype(feats[c])]
    cat = [c for c in feats.columns if c not in num]
    print(f"Adult: {len(df)} rows from {src}; positive rate (>50K) {y.mean():.3f}; {len(num)} numeric + {len(cat)} categorical features; "
          f"sensitive attributes (evaluation only): sex {sorted(set(sex))}, race {sorted(set(race))}")
    if "SYNTHETIC" not in src and abs(len(df) - 48842) > 100:
        print(f"  [warn] expected about 48,842 rows, got {len(df)}")

    strat = pd.Series(sex) + "_" + pd.Series(y.astype(str))
    idx = np.arange(len(df))
    itr, ite = train_test_split(idx, test_size=fc["test_size"], random_state=seed, stratify=strat)

    def fit(w):
        pre = ColumnTransformer([("num", StandardScaler(), num),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(C=fc["C"], max_iter=2000))])
        pipe.fit(feats.iloc[itr], y[itr], clf__sample_weight=w)
        return pipe

    models = {"baseline": fit(None),
              "reweighted(sex)": fit(reweigh(y[itr], sex[itr])),
              "reweighted(race)": fit(reweigh(y[itr], race[itr]))}
    yt = y[ite]
    gm_rows, sum_rows = [], []
    for attr, g in (("sex", sex[ite]), ("race", race[ite])):
        for name, pipe in models.items():
            p = pipe.predict(feats.iloc[ite])
            gm = group_metrics(yt, p, g, fc["min_group_size"])
            dpd, eod = fairness_gaps(gm, fc["min_group_size"])
            ci = bootstrap_gaps(yt, p, g, fc["min_group_size"], fc["bootstrap"], seed)
            gm.insert(0, "model", name)
            gm.insert(0, "attribute", attr)
            gm_rows.append(gm)
            sum_rows.append({"attribute": attr, "model": name,
                             "intended_mitigation": name == f"reweighted({attr})",
                             "accuracy": float((p == yt).mean()), "positive_rate": float(p.mean()),
                             "DPD": dpd, "DPD_95ci": f"[{ci[0, 0]:.3f}, {ci[1, 0]:.3f}]",
                             "EOD": eod, "EOD_95ci": f"[{ci[0, 1]:.3f}, {ci[1, 1]:.3f}]"})
    gm_all, sm = pd.concat(gm_rows, ignore_index=True), pd.DataFrame(sum_rows)
    notes = [f"Data: {src}, {len(df)} rows; train {len(itr)} / test {len(ite)}; model = logistic regression, sensitive attributes excluded from the inputs.",
             "DPD = max positive rate - min positive rate over groups; EOD = max(TPR range, FPR range). Intervals: bootstrap over the test set.",
             f"Groups with fewer than {fc['min_group_size']} test samples are shown but not used for the max/min."]
    for attr in ("sex", "race"):
        b = sm[(sm.attribute == attr) & (sm.model == "baseline")].iloc[0]
        m = sm[(sm.attribute == attr) & (sm.model == f"reweighted({attr})")].iloc[0]
        notes.append(f"{attr}: reweighting changes accuracy {b.accuracy:.4f} -> {m.accuracy:.4f} ({(m.accuracy - b.accuracy) * 100:+.2f} points), "
                     f"DPD {b.DPD:.3f} -> {m.DPD:.3f}, EOD {b.EOD:.3f} -> {m.EOD:.3f}.")
    gm_all.to_csv(res / "task3_group_metrics.csv", index=False)
    save_table(res, "task3_summary", sm, notes, "Task 3 - fairness summary (test set)")
    text = (res / "task3_summary.md").read_text(encoding="utf-8")
    for attr in ("sex", "race"):
        for name in ("baseline", f"reweighted({attr})"):
            d = gm_all[(gm_all.attribute == attr) & (gm_all.model == name)].drop(columns=["attribute", "model"])
            text += f"\n### Per-group metrics - {attr}, {name}\n\n{md_table(d)}\n"
    (res / "task3_fairness.md").write_text(text, encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, attr in zip(axes, ("sex", "race")):
        d = gm_all[gm_all.attribute == attr]
        groups = list(d[d.model == "baseline"].group)
        xs = np.arange(len(groups))
        for k, name in enumerate(("baseline", f"reweighted({attr})")):
            ax.bar(xs + (k - .5) * .38, d[d.model == name].set_index("group").loc[groups, "positive_rate"], .38, label=name)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{g}\n(n={int(d[(d.model == 'baseline') & (d.group == g)].n.iloc[0])})" for g in groups],
                           fontsize=7, rotation=12 if attr == "race" else 0)
        ax.set(ylabel="positive rate (predicted >50K)", title=f"By {attr}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "task3_fairness.png", dpi=140)
    plt.close(fig)
    save_json(res, "task3_summary", {"source": src, "rows": int(len(df)), "summary": sm.to_dict("records"), "notes": notes,
                                     "synthetic": "SYNTHETIC" in src})


# --------------------------------------------------------------------------
# Task 4: model card (numbers are filled in from the results of the other tasks)
# --------------------------------------------------------------------------
def _load(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def task4(cfg, ctx):
    res = ctx["res"]
    t1, t2, t3 = (_load(res / f"task{i}_summary.json") for i in (1, 2, 3))
    proj = _load(HERE / "project" / "results" / "hardening_summary.json")
    base = _load(HERE.parent / "lab08" / "project" / "results" / "metrics.json")
    missing = [n for n, v in (("task 1", t1), ("task 2", t2), ("task 3", t3), ("task 5 (project/harden_project.py)", proj)) if v is None]
    todo = lambda name: f"_({name} has not been run yet)_"
    L = []
    add = L.append
    add("# Model card\n")
    add("This card documents the individual-project model (traffic-sign recognition, GTSRB) in section A, with the robustness work of "
        "Lab 11. Sections B and C document the two other models used in this lab.\n")

    # ---------------- A: project model
    add("## A. Traffic-sign classifier (individual project model)\n")
    add("### Model details\n")
    if base:
        m = base["model"]
        add(f"- Architecture: `{m['name']}`, 4 convolution blocks (widths {m['widths']}), global average pooling, linear head, 43 classes; "
            f"{m['parameters']:,} parameters, {m['size_kb']} KB; median latency {m['latency_ms_median_bs1_1thread']} ms (batch 1, 1 CPU thread).")
        add(f"- Stage: {base['stage']}; training: {base['training']['epochs']} epochs, {base['training']['optimizer']}, "
            f"augmentation (rotation, shift, zoom, brightness, contrast; no flips), seed {base['training']['seed']}.")
    else:
        add(todo("Lab 8 project/pipeline"))
    if proj:
        add(f"- Hardened version: {proj['fix']['description']}")
    add("\n### Intended use\n")
    add("- Intended: recognising the 43 German traffic-sign classes of GTSRB from a cropped, roughly centred sign image on a small device, "
        "as a research and teaching prototype for compact models (knowledge distillation project).")
    add("- Out of scope: any safety-relevant use (driver assistance, autonomous driving) without a much larger validation; signs of other countries; "
        "full-scene detection (the model classifies a crop, it does not find signs); night-time, heavy rain or snow, or damaged signs, which are not represented in the data.")
    add("\n### Data\n")
    if base:
        d = base["data"]
        add(f"- GTSRB (German Traffic Sign Recognition Benchmark): {d['train_images']} training, {d['validation_images']} validation, {d['test_images']} test images, "
            f"resized to 32x32 RGB. Training/validation split **by physical sign (track)** so the 30 frames of one sign never appear on both sides.")
        add(f"- Normalisation statistics from the training split only: mean {d['normalisation']['mean']}, std {d['normalisation']['std']}.")
    add("- Known data limits: strong class imbalance (about 10x between the largest and smallest class), photos taken in Germany in daylight on roads, "
        "no demographic information (no personal data apart from incidental background).")
    add("\n### Metrics\n")
    if base:
        add(f"- Clean test accuracy {base['test']['accuracy']} (macro-F1 {base['test']['macro_f1']}) before hardening; targets from the proposal: "
            f"accuracy >= {base['targets']['test_accuracy_at_least']}, latency <= {base['targets']['latency_ms_at_most']} ms, size <= {base['targets']['size_mb_at_most']} MB.")
    if proj:
        add(f"- After hardening: clean accuracy {proj['after']['clean_accuracy']:.4f} (before {proj['before']['clean_accuracy']:.4f}).")
        add(f"- Most serious weakness found: **{proj['weakness']['name']}** ({proj['weakness']['description']}); accuracy there "
            f"{proj['before']['weak_metric']:.4f} -> {proj['after']['weak_metric']:.4f} after the fix.")
        add("- Robustness (accuracy under the Lab 11 corruptions) and the error-slice table are in `project/results/hardening_report.md`.")
    else:
        add(todo("task 5"))
    add("\n### Limitations\n")
    add("- Accuracy drops under image noise, blur and strong brightness changes (numbers in the hardening report); the fix was tested on the corruptions listed in the manual, "
        "not on real fog, rain, motion blur, or lens dirt.")
    add("- Similar-looking classes (the speed-limit signs 20-120 km/h, danger signs with similar pictograms) are the typical errors; a wrong speed limit is a more serious error than a wrong class among rare signs.")
    add("- A single test set from the same distribution as the training data: no guarantee for other cameras, countries or sign designs. "
        "No uncertainty estimate is output; the softmax confidence is not calibrated.")
    add("- The model is not protected against deliberate attacks (adversarial stickers or patches); adversarial training was evaluated on the Fashion-MNIST model only (section B).")
    add("\n### Ethical considerations\n")
    add("- Safety: a wrong sign reading in a vehicle can cause harm. The model must not be the only source of information; it needs a fallback (map data, driver confirmation) and monitoring for drift (see Lab 10).")
    add("- Fairness: the data has no people as labels, so group fairness metrics do not apply directly, but performance differs by region/sign design and by lighting; "
        "deploying it in a country with different signs would silently fail.")
    add("- Privacy: images of roads can contain people and number plates; any collection of new data for retraining needs a data-protection review.")
    add("- Environment: training is small (minutes on a laptop CPU), which is part of the project's purpose (compact models).")

    # ---------------- B: Fashion-MNIST
    add("\n## B. Fashion-MNIST CNN (tasks 1 and 2)\n")
    if t1 and t2:
        tr = pd.DataFrame(t2["tradeoff"])
        b = tr[tr.model == "baseline"].iloc[0]
        a = tr[tr.model == t2["main_model"]].iloc[0]
        add(f"- Model: Lab 8 baseline CNN (conv16-conv32-linear, about 20 k parameters); 10 clothing classes; 28x28 grayscale; trained on 55,000 images; tested on the official 10,000.")
        add(f"- Intended use: teaching and benchmarking of robustness methods. Not for retail decisions on real products.")
        add(f"- Clean accuracy {b.clean_acc:.4f}; under FGSM eps 0.03 {b['FGSM@0.03']:.4f}; adversarially trained model (eps {t2['train_eps']:g}): "
            f"clean {a.clean_acc:.4f}, FGSM eps 0.03 {a['FGSM@0.03']:.4f}.")
        add("- Limitations: sensitive to noise and blur beyond the tested levels; adversarial training was tested against FGSM and PGD-10 only (white-box); no certified robustness.")
        add("- Ethical considerations: low risk; the dataset contains product images only, no people.")
    else:
        add(todo("tasks 1 and 2"))

    # ---------------- C: Adult
    add("\n## C. Income classifier on Adult (task 3)\n")
    if t3:
        sm = pd.DataFrame(t3["summary"])
        add(f"- Model: logistic regression on the Adult census-income data ({t3['rows']} rows, source: {t3['source']}); predicts whether income exceeds 50,000 USD/year. "
            "Sex and race are **not** inputs; they are used only to evaluate fairness.")
        add("- Intended use: demonstration of fairness measurement and mitigation. **Not** for credit, hiring, insurance, housing or any decision about people: "
            "the data is from the 1994 US census, the label is a proxy for income, and the groups are coarse.")
        for attr in ("sex", "race"):
            b = sm[(sm.attribute == attr) & (sm.model == "baseline")].iloc[0]
            m = sm[(sm.attribute == attr) & (sm.model == f"reweighted({attr})")].iloc[0]
            add(f"- {attr}: baseline accuracy {b.accuracy:.4f}, demographic parity difference {b.DPD:.3f} {b.DPD_95ci}, equalized-odds difference {b.EOD:.3f} {b.EOD_95ci}; "
                f"with reweighting: accuracy {m.accuracy:.4f}, DPD {m.DPD:.3f} {m.DPD_95ci}, EOD {m.EOD:.3f} {m.EOD_95ci}.")
        add("- Limitations: other features (relationship, marital status, occupation) are proxies for sex, so excluding the attribute does not remove the effect; "
            "small race groups give wide intervals; reweighting trades some accuracy for a smaller gap and does not guarantee equal error rates.")
        add("- Ethical considerations: the differences measured reflect the data (historical pay gaps), not a property of the people; a model that copies them would repeat the inequality. "
            "Fairness metrics can conflict with each other and with accuracy; the choice of metric is a decision for the people affected and the responsible organisation, not a technical default.")
        if t3.get("synthetic"):
            add("\n> **The Adult numbers above come from a synthetic stand-in (code test). Re-run `python lab11.py --tasks 3` with the real data.**")
    else:
        add(todo("task 3"))
    if missing:
        add(f"\n> Sections not filled yet: {', '.join(missing)}. Run them and re-run `python lab11.py --tasks 4`.")
    (HERE / "model_card.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nWrote model_card.md" + (f" (missing: {', '.join(missing)})" if missing else ""))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--weights", help="Lab 8 baseline weights (default from config)")
    ap.add_argument("--data-root", help="Fashion-MNIST folder (default from config)")
    ap.add_argument("--adult-csv", help="local copy of the Adult data (csv with the UCI/OpenML column names)")
    ap.add_argument("--synthetic-adult", action="store_true", help="code test only: random data instead of Adult")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    res = HERE / (cfg["output_dir"] + ("_quick" if args.quick else ""))
    res.mkdir(exist_ok=True)
    set_seed(cfg["seed"])
    torch.set_num_threads(max(1, torch.get_num_threads()))
    ctx = {"res": res, "quick": args.quick}
    print(f"Lab 11 | torch {torch.__version__} | python {platform.python_version()} | tasks {args.tasks}")
    if set(args.tasks) & {1, 2}:
        ctx["data"] = load_fashion(cfg, args.quick)
        ctx["baseline"], ctx["baseline_src"] = get_baseline(cfg, ctx["data"], args)
        print(f"Baseline clean test accuracy: {R.accuracy(ctx['baseline'], *ctx['data']['test']):.4f}")
    if 1 in args.tasks:
        task1(cfg, ctx)
    if 2 in args.tasks:
        task2(cfg, ctx)
    if 3 in args.tasks:
        task3(cfg, ctx, args)
    if 4 in args.tasks:
        task4(cfg, ctx)
    print(f"\nDone. Results in {res}")


if __name__ == "__main__":
    main()
