import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import box

from sprayzone import buffer, geo, metrics

SQUARE = np.array([[10, 10], [19, 10], [19, 19], [10, 19]])  # 10 x 10 px when filled


def test_coverage_of_partially_covered_polygon():
    pred = np.zeros((32, 32), np.uint8)
    pred[:, 10:16] = 1  # 6 of 10 columns
    cov = metrics.polygon_coverages(pred, [SQUARE])
    assert np.isclose(cov[0], 0.6)
    assert metrics.target_recall(cov, 0.60) == 1.0
    assert metrics.target_recall(cov, 0.75) == 0.0


def test_target_recall_counts_polygons_not_pixels():
    big = np.array([[0, 0], [29, 0], [29, 29], [0, 29]])
    small = np.array([[40, 40], [42, 40], [42, 42], [40, 42]])
    pred = np.zeros((50, 50), np.uint8)
    pred[40:43, 40:43] = 1  # only the small polygon is covered
    cov = metrics.polygon_coverages(pred, [big, small])
    assert metrics.target_recall(cov, 0.6) == 0.5


def test_pixel_metrics():
    target = np.zeros((10, 10), np.uint8)
    target[:, :5] = 1
    pred = np.zeros((10, 10), np.uint8)
    pred[:, 3:8] = 1
    m = metrics.evaluate([pred.astype(float)], [target], [[]], threshold=0.5)
    # tp=20, fp=30, fn=30
    assert np.isclose(m["dice_micro"], 40 / 100)
    assert np.isclose(m["fp_ratio"], 30 / 50)
    assert np.isclose(m["fn_ratio"], 30 / 50)


def test_negative_tile_rates():
    empty = np.zeros((8, 8), np.uint8)
    noisy = empty.copy()
    noisy[0, 0] = 1
    m = metrics.evaluate([empty.astype(float), noisy.astype(float)], [empty, empty], [[], []], 0.5)
    assert m["negative_tile_fp_rate"] == 0.5


def test_threshold_selection_prefers_higher_on_ties():
    target = np.zeros((4, 4), np.uint8)
    target[:2] = 1
    prob = target * 0.95  # any threshold below 0.95 gives the same dice
    assert metrics.select_threshold([prob], [target]) == 0.9


def test_radius_matches_paper_setup():
    # 50 m tile at 512 px: 9.77 cm/px, 1.5 m -> 15 px
    assert buffer.radius_to_px(1.5, buffer.tile_gsd_m(512)) == 15
    assert buffer.radius_to_px(1.5, buffer.tile_gsd_m(2500)) == 75


def test_dilation_of_a_point_is_a_disk():
    m = np.zeros((101, 101), np.uint8)
    m[50, 50] = 1
    d = buffer.dilate(m, 20)
    assert abs(d.sum() - np.pi * 20 ** 2) / (np.pi * 20 ** 2) < 0.05
    assert d[50, 70] == 1 and d[50, 71] == 0


def test_dilation_commutes_with_threshold():
    rng = np.random.default_rng(0)
    p = rng.random((64, 64)).astype(np.float32)
    for t in (0.3, 0.7, 0.95):
        a = buffer.dilate(p, 3) > t
        b = buffer.dilate((p > t).astype(np.uint8), 3).astype(bool)
        assert np.array_equal(a, b)


def test_buffered_target_merges_close_polygons():
    a = np.array([[100, 100], [102, 100], [102, 102], [100, 102]])
    b = a + [20, 0]  # 20 px apart < 2 * 15 px radius
    t = buffer.buffered_target([a, b], 512, 512)
    assert t[101, 111] == 1


def test_sliding_windows_cover_raster():
    wins = geo.sliding_windows(1000, 700, 300, 240)
    cover = np.zeros((700, 1000), bool)
    for w in wins:
        cover[w.row_off:w.row_off + w.height, w.col_off:w.col_off + w.width] = True
    assert cover.all()


def test_vectorize_merge_and_filter():
    gsd = 0.1
    tr = from_origin(0.0, 100.0, gsd, gsd)
    m = np.zeros((200, 200), np.uint8)
    m[10:50, 10:50] = 1   # 4 m x 4 m = 16 m2
    m[100:103, 100:103] = 1  # 0.09 m2, below the 0.5 m2 minimum
    polys = geo.mask_to_polygons(m, tr)
    assert len(polys) == 2
    # an overlapping prediction from a neighboring window merges into the same zone
    polys.append(box(4.0, 93.0, 5.5, 97.0))  # 1.5 m x 4 m, 2 m2 shared
    merged = geo.merge_polygons(polys)
    assert len(merged) == 1
    assert np.isclose(merged[0].area, 16 + 6 - 2, atol=0.01)


def test_threshold_grid_starts_below_010():
    assert metrics.THRESHOLD_CANDIDATES[0] == 0.02 and metrics.THRESHOLD_CANDIDATES[-1] == 0.9
    assert len(metrics.THRESHOLD_CANDIDATES) == 25


def test_buffer_uses_the_longer_side_of_truncated_tiles():
    pt = [np.array([[100, 50], [101, 50], [101, 51], [100, 51]])]
    t = buffer.buffered_target(pt, 160, 512)  # 50 m along the 512 px side
    assert t[50, 100 - 15] == 1 and t[50, 100 - 17] == 0
    t = buffer.buffered_target([p[:, ::-1] for p in pt], 512, 160)
    assert t[100 - 15, 50] == 1 and t[100 - 17, 50] == 0


def test_area_metrics():
    weed = np.zeros((10, 10), np.uint8)
    weed[4:6, 4:6] = 1
    ring = np.zeros((10, 10), np.uint8)
    ring[3:7, 3:7] = 1
    pred = np.zeros((10, 10), np.uint8)
    pred[3:7, 5:9] = 1  # 8 px inside the ring, 8 outside, covers 2 of 4 weed pixels
    valid = np.ones((10, 10), np.uint8)
    valid[:, 8:] = 0    # 80 imaged pixels; 4 predicted pixels fall outside
    m = metrics.area_metrics([pred], [weed], [ring], [valid])
    assert np.isclose(m["area_pct"], 100 * 12 / 80)
    assert np.isclose(m["waste_pct"], 100 * 4 / 80)
    assert np.isclose(m["missed_pct"], 50)


def test_window_resize_is_antialiased():
    stripes = np.zeros((3584, 3584, 3), np.uint8)
    stripes[:, ::2] = 255  # 1 px stripes must average to mid gray, not alias
    out = geo.resize_window(stripes, 512)
    assert out.shape == (512, 512, 3)
    assert abs(float(out[8:-8, 8:-8].mean()) - 127.5) < 3 and out[8:-8, 8:-8].std() < 10
