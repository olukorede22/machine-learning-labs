"""The model artifact: an ONNX file, loaded once with ONNX Runtime."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "model" / "cnn.onnx"
DEFAULT_CARD = ROOT / "model" / "model_card.json"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class OnnxModel:
    """Loads the ONNX file once (in __init__) and keeps the session for the lifetime of the process."""

    loads = 0   # how many times a session was created in this process (tests check that it is 1 per app)

    def __init__(self, path=DEFAULT_MODEL, card_path=DEFAULT_CARD, threads=1):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"model file not found: {path} (run scripts/setup_artifacts.py first)")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads      # one thread per request: concurrency comes from many requests
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.path = path
        self.sha256 = sha256_file(path)
        self.card = json.loads(Path(card_path).read_text(encoding="utf-8")) if Path(card_path).exists() else {}
        OnnxModel.loads += 1

    def predict_proba(self, batch):
        """batch: float32 array (N, 1, 28, 28) -> probabilities (N, 10)."""
        logits = self.session.run(None, {self.input_name: batch.astype(np.float32, copy=False)})[0]
        return softmax(logits)
