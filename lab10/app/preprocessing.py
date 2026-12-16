"""Input schema and validation for the Fashion-MNIST service.

Input schema  : one 28x28 grayscale image, float32, ALREADY NORMALISED with the training statistics
                (pixel/255 - MEAN) / STD, the same normalisation as Labs 6, 8 and 9.
Output schema : 10 class probabilities (softmax), they sum to 1.
"""
import math

import numpy as np

MEAN = 0.2860
STD = 0.3530
SIZE = 28
# a raw pixel of 0 maps to MIN_VALUE and a raw pixel of 255 maps to MAX_VALUE
MIN_VALUE = (0.0 - MEAN) / STD          # -0.8102
MAX_VALUE = (1.0 - MEAN) / STD          #  2.0227
TOLERANCE = 1e-3                        # float32 rounding of the client
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class InputError(ValueError):
    """The request is invalid. The message is returned to the client in a 400 response."""


def normalize_uint8(images):
    """Raw Fashion-MNIST pixels (0-255, shape (N,28,28) or (28,28)) -> normalised float32."""
    x = np.asarray(images, dtype=np.float32) / 255.0
    return ((x - MEAN) / STD).astype(np.float32)


def validate_image(image):
    """Check a decoded JSON image and return a float32 array of shape (1, 1, 28, 28).

    Raises InputError with a message that says exactly what is wrong."""
    if not isinstance(image, list):
        raise InputError(f"'image' must be a list of {SIZE} rows, got {type(image).__name__}")
    if len(image) != SIZE:
        raise InputError(f"'image' must have {SIZE} rows, got {len(image)}")
    for r, row in enumerate(image):
        if not isinstance(row, list):
            raise InputError(f"row {r} must be a list of {SIZE} numbers, got {type(row).__name__}")
        if len(row) != SIZE:
            raise InputError(f"row {r} must have {SIZE} values, got {len(row)}")
        for c, v in enumerate(row):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise InputError(f"pixel [{r}][{c}] must be a number, got {type(v).__name__}")
            if not math.isfinite(v):
                raise InputError(f"pixel [{r}][{c}] is not finite ({v})")
    arr = np.asarray(image, dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if lo < MIN_VALUE - TOLERANCE or hi > MAX_VALUE + TOLERANCE:
        raise InputError(f"pixel values must be normalised and lie in [{MIN_VALUE:.4f}, {MAX_VALUE:.4f}]; "
                         f"found min {lo:.4f}, max {hi:.4f}. Normalise with (pixel/255 - {MEAN}) / {STD}")
    return arr.reshape(1, 1, SIZE, SIZE)
