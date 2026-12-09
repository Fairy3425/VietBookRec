"""Grid-edge tuning extension tests (vbr.tuning) on synthetic parameter grids."""

from vbr.run import expand_grid
from vbr.tuning import edge_axes, extend_axis, open_edges, round2_grid


def test_extend_geometric_and_arithmetic_and_integer():
    assert extend_axis([0.001, 0.005, 0.01], "low") == [0.000316, 0.0001]
    assert extend_axis([20, 50, 100, 200], "high") == [431, 928]
    assert extend_axis([0, 10, 50], "high") == [75, 100]  # contains 0 -> arithmetic
    assert extend_axis([0.2, 0.5], "high", (0.0, 0.9)) == [0.8]  # 1.1 is past the limit
    assert extend_axis([0.0, 0.3], "low") == []  # cannot go below 0: bounded edge


def test_edges_ignore_none_and_non_numeric_axes():
    tried = {"window_days": [None, 365, 180, 90], "fields": [["a"], ["a", "b"]], "lr": [0.1, 0.2]}
    assert edge_axes(tried, {"window_days": 90, "fields": ["a"], "lr": 0.15}) == {"window_days": "low"}
    assert edge_axes(tried, {"window_days": None, "lr": 0.2}) == {"lr": "high"}


def test_round2_centres_the_edge_axis_and_skips_done_configs():
    cfg = {"fixed": {"idf": True}, "grid": {"k": [20, 50, 100, 200], "shrinkage": [0, 10, 50]}}
    done = expand_grid(cfg)
    selected = {"idf": True, "k": 200, "shrinkage": 10}
    todo = round2_grid(cfg["grid"], cfg["fixed"], selected, done)
    assert {t["k"] for t in todo} == {431, 928}  # 100 and 200 were already run with these shrinkages
    assert {t["shrinkage"] for t in todo} == {0, 10, 50}  # neighbours of the selected value
    assert all(t["idf"] is True for t in todo) and len(todo) == 6
    assert round2_grid(cfg["grid"], cfg["fixed"], selected, done) == todo  # deterministic


def test_no_round2_without_an_open_edge():
    grid = {"lr": [0.001, 0.005, 0.01], "dropout": [0.0, 0.3]}
    assert round2_grid(grid, {}, {"lr": 0.005, "dropout": 0.3}, [], {"dropout": [0.0, 0.3]}) == []
    assert open_edges(grid, {"lr": 0.005, "dropout": 0.0}) == {}  # 0 lower edge is bounded


def test_round2_budget_is_capped_and_sampled_reproducibly():
    grid = {"lr": [0.0005, 0.001, 0.005], "dropout": [0.2, 0.5], "blocks": [1, 2]}
    sel = {"lr": 0.005, "dropout": 0.5, "blocks": 2}
    todo = round2_grid(grid, {}, sel, [], {"dropout": [0.0, 0.9], "blocks": [1, 4]})
    assert len(todo) == 12 and todo == round2_grid(grid, {}, sel, [], {"dropout": [0.0, 0.9], "blocks": [1, 4]})
    assert all(t["dropout"] <= 0.9 and t["blocks"] <= 4 for t in todo)
