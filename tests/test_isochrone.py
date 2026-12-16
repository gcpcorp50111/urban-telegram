import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
from skimage import io
from skimage.measure import label
from skimage.draw import polygon


MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "isochrone-2.py"), run_name="lib")
USER_CONFIG = MODULE["USER_CONFIG"]
run_analysis_pipeline = MODULE["run_analysis_pipeline"]
pixels_per_minute = MODULE["pixels_per_minute"]
walk_speed = MODULE["walk_speed"]
crossing_wait_minutes = MODULE["crossing_wait_minutes"]

GREEN = np.array([100, 211, 73], dtype=np.uint8)
BLACK = np.array([8, 8, 10], dtype=np.uint8)
WHITE = np.array([255, 255, 255], dtype=np.uint8)
RED = np.array([226, 1, 19], dtype=np.uint8)
STAIRS = np.array([0, 112, 192], dtype=np.uint8)


def analyze(tmp_path, image, start):
    old_start = USER_CONFIG.START_POINT
    old_profile = USER_CONFIG.PROFILE
    old_crossing_model = USER_CONFIG.CROSSING_MODEL
    try:
        USER_CONFIG.START_POINT = start
        image_path = tmp_path / "synthetic.png"
        io.imsave(image_path, image, check_contrast=False)
        return run_analysis_pipeline(str(image_path), str(tmp_path / "output"), "TEST")
    finally:
        USER_CONFIG.START_POINT = old_start
        USER_CONFIG.PROFILE = old_profile
        USER_CONFIG.CROSSING_MODEL = old_crossing_model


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
    cfg = USER_CONFIG
    old_base, old_factor = cfg.PENALTY_BASE, cfg.PENALTY_FACTOR
    try:
        result = analyze(tmp_path, image, (36, 40))
        actual = result[36, 170]
        nominal = crossing_wait_minutes(cfg, 60 * cfg.METERS_PER_PIXEL)
        cfg.PENALTY_BASE = cfg.PENALTY_FACTOR = 0
        baseline = analyze(tmp_path, image, (36, 40))[36, 170]
        extra = actual - baseline
        assert 0.9 * nominal <= extra <= 1.2 * nominal
    finally:
        cfg.PENALTY_BASE, cfg.PENALTY_FACTOR = old_base, old_factor


def test_pixels_per_minute_matches_speed_and_scale():
    assert pixels_per_minute(USER_CONFIG) == (
        walk_speed(USER_CONFIG) / USER_CONFIG.METERS_PER_PIXEL
    )


def test_partial_crosswalk_entry_has_no_wait(tmp_path):
    image = np.full((80, 200, 3), GREEN, dtype=np.uint8)
    image[:, 70:130] = WHITE
    image[30:42, 70:130] = RED
    result = analyze(tmp_path, image, (36, 40))
    assert abs(result[36, 80] - 40 / pixels_per_minute(USER_CONFIG)) < 0.05


def test_diagonal_crosswalk_wait_penalty(tmp_path):
    # A 60 px wide road rotated 45 degrees, crossed by a 60 x 12 px crosswalk.
    size = 301
    image = np.full((size, size, 3), GREEN, dtype=np.uint8)
    angle = np.deg2rad(45)
    across = np.array([np.sin(angle), np.cos(angle)])   # crossing direction (row, col)
    along = np.array([np.cos(angle), -np.sin(angle)])   # road direction
    centre = np.array([150.0, 150.0])

    def rotated_rect(half_across, half_along):
        corners = [centre + a * half_across * across + b * half_along * along
                   for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        return polygon([p[0] for p in corners], [p[1] for p in corners], (size, size))

    image[rotated_rect(30, 400)] = WHITE
    image[rotated_rect(30, 6)] = RED
    start = tuple((centre - 60 * across).astype(int))
    end = tuple((centre + 60 * across).astype(int))
    cfg = USER_CONFIG
    old_base, old_factor = cfg.PENALTY_BASE, cfg.PENALTY_FACTOR
    try:
        actual = analyze(tmp_path, image, start)[end]
        nominal = crossing_wait_minutes(cfg, 60 * cfg.METERS_PER_PIXEL)
        cfg.PENALTY_BASE = cfg.PENALTY_FACTOR = 0
        baseline = analyze(tmp_path, image, start)[end]
        assert 0.9 * nominal <= actual - baseline <= 1.2 * nominal
    finally:
        cfg.PENALTY_BASE, cfg.PENALTY_FACTOR = old_base, old_factor


def test_stairs_are_inaccessible_to_wheelchair(tmp_path):
    image = np.full((60, 120, 3), GREEN, dtype=np.uint8)
    image[:, 58:62] = STAIRS
    old_profile = USER_CONFIG.PROFILE
    try:
        USER_CONFIG.PROFILE = "general"
        general = analyze(tmp_path, image, (30, 10))
        USER_CONFIG.PROFILE = "wheelchair"
        wheelchair = analyze(tmp_path, image, (30, 10))
        assert np.isfinite(general[30, 100])
        assert not np.isfinite(wheelchair[30, 100])
    finally:
        USER_CONFIG.PROFILE = old_profile


def test_signal_crossing_wait_formula():
    cfg = USER_CONFIG
    old_model = cfg.CROSSING_MODEL
    try:
        cfg.CROSSING_MODEL = "signal"
        assert crossing_wait_minutes(cfg, 60 * cfg.METERS_PER_PIXEL) == 80**2 / (2 * 120) / 60
    finally:
        cfg.CROSSING_MODEL = old_model
