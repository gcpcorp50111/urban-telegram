import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
from skimage import io
from skimage.measure import label, regionprops


MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "isochrone-2.py"), run_name="lib")
USER_CONFIG = MODULE["USER_CONFIG"]
run_analysis_pipeline = MODULE["run_analysis_pipeline"]

GREEN = np.array([100, 211, 73], dtype=np.uint8)
BLACK = np.array([8, 8, 10], dtype=np.uint8)
WHITE = np.array([255, 255, 255], dtype=np.uint8)
RED = np.array([226, 1, 19], dtype=np.uint8)


def analyze(tmp_path, image, start):
    old_start = USER_CONFIG.START_POINT
    try:
        USER_CONFIG.START_POINT = start
        image_path = tmp_path / "synthetic.png"
        io.imsave(image_path, image, check_contrast=False)
        return run_analysis_pipeline(str(image_path), str(tmp_path / "output"), "TEST")
    finally:
        USER_CONFIG.START_POINT = old_start


def test_start_inside_wall_returns_none(tmp_path):
    image = np.empty((60, 60, 3), dtype=np.uint8)
    image[:, :30] = GREEN
    image[:, 30:] = BLACK

    assert analyze(tmp_path, image, (30, 45)) is None


def test_one_pixel_wall_blocks_path(tmp_path):
    image = np.full((60, 120, 3), GREEN, dtype=np.uint8)
    image[:, 60] = BLACK

    result = analyze(tmp_path, image, (30, 5))

    assert not np.isfinite(result[30, 110])


def test_crosswalk_wait_penalty_is_included(tmp_path):
    image = np.full((80, 200, 3), GREEN, dtype=np.uint8)
    image[:, 70:130] = WHITE
    image[30:42, 70:130] = RED

    result = analyze(tmp_path, image, (36, 40))

    red_mask = np.all(image == RED, axis=2)
    props = regionprops(label(red_mask, connectivity=2))
    assert len(props) == 1
    nominal_wait = USER_CONFIG.PENALTY_BASE + (
        props[0].major_axis_length
        * USER_CONFIG.METERS_PER_PIXEL
        * USER_CONFIG.PENALTY_FACTOR
    )
    walking_time = 130 / USER_CONFIG.PIXELS_PER_MINUTE
    actual = result[36, 170]
    assert actual > walking_time + 0.6 * nominal_wait
    assert actual < walking_time + 1.1 * nominal_wait


def test_pixels_per_minute_matches_speed_and_scale():
    assert USER_CONFIG.PIXELS_PER_MINUTE == (
        USER_CONFIG.WALK_SPEED_M_PER_MIN / USER_CONFIG.METERS_PER_PIXEL
    )
