"""Tests of drift detection, alerting and the retraining policy."""
import numpy as np
import pytest

from app.monitoring import (RequestLogger, by_day, drift_test, evaluate_window, load_reference, psi,
                            read_log, retraining_decision)


@pytest.fixture(scope="module")
def ref():
    return load_reference()


def records(mean, std):
    return [{"status": 200, "time": "2026-12-01T10:00:00+00:00", "input_mean": float(m), "input_std": float(s)}
            for m, s in zip(mean, std)]


def test_same_distribution_gives_no_alert():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 500)
    r = drift_test(a, b)
    assert r["ks_p"] > 0.01 and r["psi"] < 0.2 and not r["alert"]


def test_shifted_distribution_alerts():
    rng = np.random.default_rng(0)
    r = drift_test(rng.normal(0, 1, 5000), rng.normal(1.0, 1, 500))
    assert r["ks_p"] < 0.01 and r["psi"] > 0.2 and r["alert"]


def test_psi_is_zero_for_identical_samples():
    x = np.random.default_rng(1).normal(size=2000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_real_inputs_do_not_alert(ref, fixed_set):
    from app.preprocessing import normalize_uint8
    x = normalize_uint8(fixed_set[0]).reshape(1000, -1)
    res = evaluate_window(ref, records(x.mean(1), x.std(1)))
    assert res["tested"] and not res["alert"]


def test_shifted_inputs_alert(ref, fixed_set):
    from app.preprocessing import normalize_uint8
    x = normalize_uint8(fixed_set[0]).reshape(1000, -1) + 0.5          # brighter than the training data
    res = evaluate_window(ref, records(x.mean(1), x.std(1)))
    assert res["tested"] and res["alert"]


def test_small_window_is_not_tested(ref):
    res = evaluate_window(ref, records([0.0] * 10, [1.0] * 10))
    assert not res["tested"] and not res["alert"]


def test_policy_three_consecutive_days():
    days = [{"day": f"d{i}", "alert": a} for i, a in enumerate([False, True, True, True, False])]
    out = retraining_decision(days, 0.9)
    assert out["first_trigger"]["day"] == "d3" and "3 consecutive" in out["first_trigger"]["reason"]


def test_policy_non_consecutive_alerts_do_not_trigger():
    days = [{"day": f"d{i}", "alert": a} for i, a in enumerate([True, True, False, True, True])]
    assert retraining_decision(days, 0.9)["first_trigger"] is None


def test_policy_accuracy_drop_over_5_points():
    days = [{"day": "d0", "alert": False, "accuracy": 0.88}, {"day": "d1", "alert": False, "accuracy": 0.83}]
    out = retraining_decision(days, 0.90)
    assert out["first_trigger"]["day"] == "d1"      # 0.90 - 0.83 = 0.07 > 0.05; 0.90 - 0.88 = 0.02 is fine


def test_logger_roundtrip_and_grouping(tmp_path):
    lg = RequestLogger(tmp_path)
    lg.log(1_700_000_000, request_id="a", status=200)
    lg.log(1_700_000_000 + 86400, request_id="b", status=200)
    days = by_day(read_log(lg.path))
    assert len(days) == 2
