import numpy as np
from PIL import Image

from ocrfree.data.preprocessing import (
    build_context_augment,
    build_target_augment,
    resize_and_pad,
)


def test_resize_and_pad_returns_expected_canvas() -> None:
    image = Image.fromarray(np.full((32, 200), 255, dtype=np.uint8))
    output = resize_and_pad(image, output_size=(32, 1024))
    assert output.size == (1024, 32)


def test_augment_builders_return_callables() -> None:
    context_aug = build_context_augment()
    target_aug = build_target_augment()
    assert callable(context_aug)
    assert callable(target_aug)
