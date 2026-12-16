"""Unit tests of the preprocessing and input validation."""
import math

import numpy as np
import pytest

from app.preprocessing import MAX_VALUE, MEAN, MIN_VALUE, STD, InputError, normalize_uint8, validate_image


def img(value=0.0):
    return [[value] * 28 for _ in range(28)]


def test_normalize_matches_training_formula():
    raw = np.array([[0, 255] + [128] * 26] * 28, dtype=np.uint8)
    x = normalize_uint8(raw)
    assert x.dtype == np.float32 and x.shape == (28, 28)
    assert x[0, 0] == pytest.approx((0 - MEAN) / STD, abs=1e-6)
    assert x[0, 1] == pytest.approx((1 - MEAN) / STD, abs=1e-6)
    assert x[0, 2] == pytest.approx((128 / 255 - MEAN) / STD, abs=1e-6)


def test_normalized_range_constants():
    assert MIN_VALUE == pytest.approx(-0.8102, abs=1e-3)
    assert MAX_VALUE == pytest.approx(2.0227, abs=1e-3)


def test_valid_image_becomes_batch_of_one():
    out = validate_image(img(0.5))
    assert out.shape == (1, 1, 28, 28) and out.dtype == np.float32


def test_integers_are_accepted():
    assert validate_image(img(1)).shape == (1, 1, 28, 28)


def test_boundary_values_are_accepted():
    assert validate_image(img(MIN_VALUE)).shape == (1, 1, 28, 28)
    assert validate_image(img(MAX_VALUE)).shape == (1, 1, 28, 28)


@pytest.mark.parametrize("bad,needle", [
    ("not a list", "list"),
    ([[0.0] * 28] * 27, "28 rows, got 27"),
    ([[0.0] * 28] * 29, "28 rows, got 29"),
    ([[0.0] * 27] + [[0.0] * 28] * 27, "row 0 must have 28 values, got 27"),
    ([0.0] * 28, "row 0 must be a list"),
])
def test_wrong_shape_has_clear_message(bad, needle):
    with pytest.raises(InputError, match=needle):
        validate_image(bad)


def test_non_numeric_pixel():
    im = img()
    im[3][4] = "x"
    with pytest.raises(InputError, match=r"pixel \[3\]\[4\] must be a number"):
        validate_image(im)


def test_boolean_pixel_is_rejected():
    im = img()
    im[0][0] = True
    with pytest.raises(InputError, match="must be a number"):
        validate_image(im)


@pytest.mark.parametrize("v", [math.nan, math.inf, -math.inf])
def test_non_finite_pixel(v):
    im = img()
    im[5][5] = v
    with pytest.raises(InputError, match="not finite"):
        validate_image(im)


@pytest.mark.parametrize("v", [MAX_VALUE + 0.5, 255.0, MIN_VALUE - 0.5, -3.0])
def test_out_of_range_says_normalise(v):
    im = img()
    im[1][1] = v
    with pytest.raises(InputError, match="normalised and lie in"):
        validate_image(im)
