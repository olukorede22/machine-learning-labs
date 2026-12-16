"""Regression tests: the deployed artifact must not get worse."""
import json
import os

import pytest

from app.model import DEFAULT_CARD, DEFAULT_MODEL, OnnxModel, sha256_file
from app.preprocessing import normalize_uint8


def threshold(card):
    # LAB10_MIN_ACCURACY exists only so the CI demo can make this test fail on purpose (see README)
    forced = os.environ.get("LAB10_MIN_ACCURACY")
    return float(forced) if forced else card["lab8_accuracy"] - 0.02


def test_accuracy_on_fixed_1000_images_meets_threshold(card, fixed_set):
    images, labels = fixed_set
    assert len(images) == 1000
    model = OnnxModel(DEFAULT_MODEL, DEFAULT_CARD)
    probs = model.predict_proba(normalize_uint8(images)[:, None])
    acc = float((probs.argmax(1) == labels).mean())
    thr = threshold(card)
    assert acc >= thr, f"accuracy {acc:.4f} on the fixed 1000 images is below the threshold {thr:.4f} (Lab 8 accuracy - 0.02)"


def test_threshold_is_lab8_accuracy_minus_002(card):
    assert card["regression_threshold"] == pytest.approx(card["lab8_accuracy"] - 0.02, abs=1e-4)


def test_model_file_matches_model_card(card):
    assert sha256_file(DEFAULT_MODEL) == card["onnx_sha256"], "cnn.onnx changed without regenerating model_card.json"
