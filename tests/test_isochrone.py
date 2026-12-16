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


# ---- Phase 3: shared core module, statistics, plots, web glue ----------------

import base64
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import isochrone_core as core  # noqa: E402
import isochrone_plot as iplot  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

config_to_params = MODULE["config_to_params"]


def two_crosswalk_image():
    """Plaza | road with two crosswalks | plaza; the start is on the left plaza."""
    image = np.full((120, 200, 3), GREEN, dtype=np.uint8)
    image[:, 70:130] = WHITE
    image[20:32, 70:130] = RED
    image[88:100, 70:130] = RED
    image[50:70, 150:154] = STAIRS
    return image


def test_core_analyze_matches_cli_pipeline(tmp_path):
    image = two_crosswalk_image()
    cli = analyze(tmp_path, image, (60, 30))
    result = core.analyze(image, config_to_params(USER_CONFIG), (60, 30))
    assert np.array_equal(result["final"], cli)
    assert result["connected_ids"] == [1, 2]


def test_branches_false_skips_branch_maps():
    image = two_crosswalk_image()
    params = core.default_params()
    with_branches = core.analyze(image, params, (60, 30), branches=True)
    without = core.analyze(image, params, (60, 30), branches=False)
    assert [pid for pid, _ in with_branches["branches"]] == [1, 2]
    assert without["branches"] == []
    assert np.array_equal(with_branches["final"], without["final"])


def test_branch_time_map_closes_other_crosswalks():
    image = two_crosswalk_image()
    params = core.default_params()
    result = core.analyze(image, params, (60, 30))
    final = result["final"]
    only_top = dict(result["branches"])[1]
    assert np.all(only_top[np.isfinite(final)] >= final[np.isfinite(final)] - 1e-9)
    # just past the bottom crosswalk: with only the top one open you must walk round
    assert only_top[94, 140] > final[94, 140] + 0.3
    assert np.isclose(only_top[26, 140], final[26, 140])


def test_area_table_counts_and_all_row():
    t = np.arange(10, dtype=float).reshape(2, 5)
    t[1, 4] = np.inf
    rows = core.area_table(t, [5, 1, 3], 0.5)
    assert [r["level_min"] for r in rows] == [1, 3, 5, "all"]
    assert [r["pixels"] for r in rows] == [2, 4, 6, 9]
    assert all(r["area_m2"] == r["pixels"] * 0.25 for r in rows)


def test_comparison_stats_definitions():
    inf = np.inf
    before = np.array([[1.0, 2.0, inf, 4.0, 10.0]])
    after = np.array([[1.0, 1.0, 3.0, inf, 6.0]])
    stats = dict(core.comparison_stats(before, after, 2.0, [2, 5]))
    assert stats["new_access_m2"] == 4.0
    assert stats["lost_access_m2"] == 4.0
    assert stats["both_reachable_m2"] == 12.0
    assert np.isclose(stats["mean_saved_min"], (0 + 1 + 4) / 3)
    assert stats["median_saved_min"] == 1.0
    assert stats["area_delta_le_2min_m2"] == 0.0      # before {1,2}; after {1,1}
    assert stats["area_delta_le_5min_m2"] == 0.0      # before {1,2,4}; after {1,1,3}
    assert all(type(v) is float for v in stats.values())
    names = [name for name, _ in core.comparison_stats(before, after, 2.0, [5, 2])]
    assert names[-2:] == ["area_delta_le_2min_m2", "area_delta_le_5min_m2"]


def test_comparison_stats_nan_without_overlap():
    before = np.array([[1.0, np.inf]])
    after = np.array([[np.inf, 2.0]])
    stats = dict(core.comparison_stats(before, after, 1.0, [5]))
    assert np.isnan(stats["mean_saved_min"]) and np.isnan(stats["median_saved_min"])


def test_rows_to_csv_format():
    text = core.rows_to_csv(["level_min", "pixels", "area_m2"],
                            [{"level_min": 1, "pixels": 3, "area_m2": 1.92}])
    assert text == "level_min,pixels,area_m2\n1,3,1.92\n"


def test_default_params_fills_stairs_and_rejects_unknown_keys():
    four = {k: v for k, v in core.DEFAULT_PALETTE.items() if k != "STAIRS"}
    params = core.default_params(palette=four)
    assert params["palette"]["STAIRS"] == core.DEFAULT_PALETTE["STAIRS"]
    try:
        core.default_params(no_such_key=1)
    except KeyError:
        pass
    else:
        raise AssertionError("unknown key accepted")


def test_figures_render_and_comparison_background_is_white(tmp_path):
    import matplotlib.pyplot as plt

    image = two_crosswalk_image()
    result = core.analyze(image, core.default_params(), (60, 30))
    model = result["model"]
    fig = iplot.heatmap_figure(model["img_gray"], result["final"], model["mask_portal"],
                               (60, 30), USER_CONFIG.LEVELS, title="t")
    assert isinstance(fig, Figure)
    plt.close(fig)

    before = result["final"]
    fig = iplot.comparison_figure(before, before, (60, 30), title=None)
    assert isinstance(fig, Figure)
    background = fig.axes[0].images[0]     # all-ones layer: white only with vmin=0, vmax=1
    plt.close(fig)
    rgba = background.cmap(background.norm(1.0))
    assert rgba[:3] == (1.0, 1.0, 1.0)


def web_glue_namespace():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    code = re.search(r'<script type="text/python"[^>]*>(.*?)</script>', html, re.S).group(1)
    ns = {}
    exec(compile(code, "index.html:python", "exec"), ns)
    return ns


def png_data_url(tmp_path, image, name):
    path = tmp_path / name
    io.imsave(path, image, check_contrast=False)
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def test_web_glue_matches_core(tmp_path):
    ns = web_glue_namespace()
    before = two_crosswalk_image()
    after = before.copy()
    after[40:52, 70:130] = RED                  # a third crosswalk in the proposal
    conf = {
        "palette": {k: v for k, v in core.DEFAULT_PALETTE.items() if k != "STAIRS"},
        "tolerance": 40, "mpp": 0.8, "ppm": 80 / 0.8, "profile": "general",
        "levels": [1, 3, 5], "branches": False,
    }
    url1 = png_data_url(tmp_path, before, "a.png")
    url2 = png_data_url(tmp_path, after, "b.png")
    res = ns["main_process"](url1, url2, [60, 30], conf)
    assert set(res) >= {"existing", "proposed", "compare", "compare_stats"}
    assert [r["level_min"] for r in res["existing"]["areas"]] == [1, 3, 5, "all"]
    assert res["existing"]["branches"] == []
    web = ns["run_pipeline_step"](url2, [60, 30], conf, "Proposed")["final_data"]
    ref = core.analyze(after, core.default_params(ppm=100.0), (60, 30), branches=False)["final"]
    assert np.array_equal(web, ref)
