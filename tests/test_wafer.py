import numpy as np

from waferscope.data import SIZE, encode, replay_order
from waferscope.inspect import Inspector, measure


def wafer(failed=()):
    grid = np.ones((30, 30), dtype=np.uint8)
    grid[0, 0] = 0
    for row, col in failed:
        grid[row, col] = 2
    return grid


def test_yield_and_clusters():
    result = measure(wafer([(5, 5), (5, 6), (6, 6), (20, 20)]))
    assert result["dies"] == 899 and result["failed"] == 4
    assert result["clusters"] == 1 and result["largest_cluster"] == 3


def test_a_clean_wafer_has_no_clusters():
    assert measure(wafer())["largest_cluster"] == 0


def test_encoding_has_a_fixed_shape():
    assert encode(wafer()).shape == (2, SIZE, SIZE)


def test_replay_order_is_stable():
    assert (replay_order(50) == replay_order(50)).all()


def test_model_finds_a_solid_centre_patch():
    grid = np.ones((40, 40), dtype=np.uint8)
    rows, cols = np.mgrid[:40, :40]
    radius = np.hypot(rows - 19.5, cols - 19.5)
    grid[radius > 20] = 0
    grid[(radius < 8) & (np.random.default_rng(1).random((40, 40)) < 0.75)] = 2
    inspector = Inspector()
    assert inspector.classify(grid).argmax() == 1  # "Center"
    heat = inspector.attention(grid)
    assert heat.shape == grid.shape and heat[20, 20] > heat[5, 20]
