"""API tests with FastAPI's TestClient."""
import json

import numpy as np
import pytest

from app.model import OnnxModel
from app.preprocessing import CLASS_NAMES, MAX_VALUE


def test_health_reports_loaded_model(client, card):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_sha256"] == card["onnx_sha256"]
    assert body["input"]["shape"] == [28, 28]


def test_predict_returns_ten_probabilities(client, good_image):
    r = client.post("/predict", json={"image": good_image})
    assert r.status_code == 200
    body = r.json()
    p = np.array(body["probabilities"])
    assert p.shape == (10,)
    assert p.sum() == pytest.approx(1.0, abs=1e-4)
    assert 0 <= body["prediction"] <= 9
    assert body["label"] == CLASS_NAMES[body["prediction"]]
    assert body["confidence"] == pytest.approx(p.max(), abs=1e-6)
    assert body["latency_ms"] > 0


def test_same_input_same_output(client, good_image):
    a = client.post("/predict", json={"image": good_image}).json()
    b = client.post("/predict", json={"image": good_image}).json()
    assert a["probabilities"] == b["probabilities"]


def test_model_is_loaded_once_per_app(tmp_path, good_image):
    from fastapi.testclient import TestClient
    from app.main import create_app
    before = OnnxModel.loads
    with TestClient(create_app(log_dir=tmp_path)) as c:
        session = c.app.state.model.session
        for _ in range(5):
            assert c.post("/predict", json={"image": good_image}).status_code == 200
        assert c.app.state.model.session is session          # same session object for every request
    assert OnnxModel.loads == before + 1                      # one load at startup, none per request


def test_wrong_shape_is_400_with_clear_message(client):
    r = client.post("/predict", json={"image": [[0.0] * 28] * 27})
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_input"
    assert "28 rows, got 27" in r.json()["message"]


def test_out_of_range_is_400(client, good_image):
    good_image[0][0] = MAX_VALUE + 1
    r = client.post("/predict", json={"image": good_image})
    assert r.status_code == 400
    assert "normalised" in r.json()["message"]


def test_raw_0_255_pixels_are_rejected(client):
    r = client.post("/predict", json={"image": [[255] * 28] * 28})
    assert r.status_code == 400


def test_missing_key_is_400(client):
    r = client.post("/predict", json={"img": []})
    assert r.status_code == 400
    assert "image" in r.json()["message"]


def test_invalid_json_is_400(client):
    r = client.post("/predict", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_image_of_wrong_type_is_400(client):
    r = client.post("/predict", json={"image": "hello"})
    assert r.status_code == 400


def test_every_request_is_logged(client, good_image):
    client.post("/predict", json={"image": good_image})
    client.post("/predict", json={"image": good_image})
    client.post("/predict", json={"image": [[0.0] * 28] * 3})          # rejected request is logged too
    lines = [json.loads(l) for l in client.log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    ok = lines[0]
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms", "status"):
        assert key in ok
    assert lines[0]["input_hash"] == lines[1]["input_hash"]
    assert lines[2]["status"] == 400 and "error" in lines[2]
