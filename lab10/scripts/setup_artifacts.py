"""Run ONCE on your machine (needs torch + torchvision, see requirements-dev.txt).

Turns the Lab 8 baseline weights into the deployment artifacts and commits nothing by itself:
  model/cnn.onnx                    the final model artifact (ONNX, dynamic batch axis)
  model/model_card.json             accuracy, hash, input/output schema, regression threshold (accuracy - 0.02)
  model/reference_stats.npz         per-image mean/std of 10,000 TRAINING images (reference for drift detection)
  tests/data/fixed_test_1000.npz    the fixed 1000 test images (raw uint8) used by the regression test

Usage (from the lab10 folder):
  python scripts/setup_artifacts.py --weights ../lab08/models/baseline.pt --data-root ../lab08/data
"""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.preprocessing import CLASS_NAMES, MEAN, STD, normalize_uint8   # noqa: E402

SEED = 42
TOLERANCE_ACC = 0.02       # manual: threshold = Lab 8 model accuracy - 0.02


class SmallCNN(nn.Module):      # same layers and names as the Lab 6 / 8 / 9 CNN
    def __init__(self, c1=16, c2=32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc = nn.Linear(c2 * 7 * 7, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc(torch.flatten(x, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT.parent / "lab08" / "models" / "baseline.pt"))
    ap.add_argument("--data-root", default=str(ROOT.parent / "lab08" / "data"))
    a = ap.parse_args()

    wp = Path(a.weights)
    if not wp.exists():
        raise SystemExit(f"weights not found: {wp}\nGive the Lab 8 baseline with --weights (lab08/models/baseline.pt)")
    ck = torch.load(wp, map_location="cpu", weights_only=True)
    model = SmallCNN(ck.get("c1", 16), ck.get("c2", 32))
    state = {k: v for k, v in ck["state"].items() if not k.startswith(("quant.", "dequant."))}
    model.load_state_dict(state)
    model.eval()

    from torchvision import datasets
    tr = datasets.FashionMNIST(a.data_root, train=True, download=True)
    te = datasets.FashionMNIST(a.data_root, train=False, download=True)
    Xte, Yte = te.data.numpy(), te.targets.numpy()
    Xtr = tr.data.numpy()

    # 1. ONNX export + check against PyTorch
    (ROOT / "model").mkdir(exist_ok=True)
    onnx_path = ROOT / "model" / "cnn.onnx"
    dummy = torch.randn(1, 1, 28, 28)
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=17,
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **kw)
    except Exception:
        torch.onnx.export(model, dummy, str(onnx_path), **kw)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = torch.from_numpy(normalize_uint8(Xte[:200])[:, None])
    with torch.inference_mode():
        ref = model(x).numpy()
    diff = float(np.abs(ref - sess.run(None, {"input": x.numpy()})[0]).max())
    assert diff < 1e-4, f"ONNX output differs from PyTorch by {diff}"

    # 2. accuracy of the artifact on the FULL official test set (this is the 'Lab 8 model accuracy')
    pred = []
    for i in range(0, len(Xte), 1000):
        b = normalize_uint8(Xte[i:i + 1000])[:, None]
        pred.append(sess.run(None, {"input": b})[0].argmax(1))
    acc = float((np.concatenate(pred) == Yte).mean())

    # 3. fixed 1000 test images for the regression test
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(Xte), 1000, replace=False))
    (ROOT / "tests" / "data").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "tests" / "data" / "fixed_test_1000.npz", images=Xte[idx].astype(np.uint8),
                        labels=Yte[idx].astype(np.int64), indices=idx)
    fixed_pred = sess.run(None, {"input": normalize_uint8(Xte[idx])[:, None]})[0].argmax(1)
    fixed_acc = float((fixed_pred == Yte[idx]).mean())

    # 4. reference distribution of the inputs (training data) for drift detection
    ridx = np.random.default_rng(SEED + 1).choice(len(Xtr), 10000, replace=False)
    ref_x = normalize_uint8(Xtr[ridx]).reshape(len(ridx), -1)
    np.savez_compressed(ROOT / "model" / "reference_stats.npz", mean=ref_x.mean(1), std=ref_x.std(1))

    card = {
        "name": "fashion-mnist-cnn", "source_weights": f"{wp.parent.name}/{wp.name}",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "onnx_opset": 17, "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "torch": torch.__version__, "python": platform.python_version(),
        "input": {"shape": [28, 28], "dtype": "float32", "normalisation": f"(pixel/255 - {MEAN}) / {STD}"},
        "output": {"classes": CLASS_NAMES, "type": "10 softmax probabilities"},
        "test_accuracy_full": round(acc, 4), "lab8_accuracy": round(acc, 4),
        "regression_tolerance": TOLERANCE_ACC, "regression_threshold": round(acc - TOLERANCE_ACC, 4),
        "fixed_1000_accuracy": round(fixed_acc, 4), "onnx_vs_torch_max_abs_diff": diff,
        "reference": "per-image mean and std of 10,000 random training images (seed 43)",
    }
    (ROOT / "model" / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(json.dumps(card, indent=2))
    print(f"\nOK. Full test accuracy {acc:.4f}; regression threshold = {acc:.4f} - {TOLERANCE_ACC} = {acc - TOLERANCE_ACC:.4f}; "
          f"fixed-1000 accuracy {fixed_acc:.4f}")


if __name__ == "__main__":
    main()
