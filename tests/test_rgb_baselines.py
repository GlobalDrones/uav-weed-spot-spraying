"""Check the optional RGB experiment without accessing any private data."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from castor_eval.loading import Prediction

pytest.importorskip("cv2")
pytest.importorskip("pyproj")
spec = importlib.util.spec_from_file_location(
    "rgb_baselines", Path(__file__).parents[1] / "scripts/rgb_baselines.py"
)
assert spec is not None and spec.loader is not None
rgb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rgb)


def test_vari_standalone() -> None:
    # OpenCV stores B, G, R. A zero denominator gets zero even when G differs from R.
    bgr = np.array(
        [[[30, 20, 10], [0, 30, 10], [0, 10, 30], [39, 30, 10], [0, 0, 0]]], dtype=np.uint8
    )
    np.testing.assert_allclose(rgb.vegetation(bgr, "vari"), [[0, 0.5, -0.5, 1, 0]])
    assert len(rgb.VARI_GRID) * len(rgb.AREAS) == 50


def test_green_indices_and_constant_otsu() -> None:
    x = np.array([[[0, 30, 10]]], dtype=np.uint8)
    np.testing.assert_allclose(rgb.vegetation(x, "exg"), [[1.25]])
    np.testing.assert_allclose(rgb.vegetation(x, "exgr"), [[1.65]])
    assert rgb.threshold(np.full((3, 3), 0.25), "otsu", None) == 0.25


def test_zone_margin_clips_and_separates_maps() -> None:
    footprints = {"M1": box(0, 0, 5, 5), "M2": box(0, 0, 5, 5)}
    pred = [Prediction("M1", box(0, 0, 1, 1), 1.0)]
    e2 = rgb.spray_zone(pred, footprints, 0)
    e3 = rgb.spray_zone(pred, footprints, 1)
    assert e2["M1"].area == 1
    assert e3["M1"].bounds == (0, 0, 2, 2)
    assert e2["M2"] is None and e3["M2"] is None
