"""Grid-edge rule (PROTOCOL §5): at most two tuning rounds, the same mechanical rule for every model.

Round 1 is the declared `grid` (<= 12 trials). If the selected value of an *ordered numeric axis* lies at the
edge of the values tried, round 2 extends that axis two steps past the edge, keeping its inner neighbour and the
edge value (so the selected value ends up inside the new axis), while every other numeric axis takes the selected
value and its immediate neighbours and non-numeric axes stay at the selected value. Combinations already run are
skipped; if more than `max_trials` remain, a seed-0 random sample is taken. No hand-picked values.

Step size: geometric when the axis has >= 3 values, all positive (ratio = (max/min)^(1/(n-1))), otherwise
arithmetic (mean gap). Integer axes stay integers. Values outside the axis limits are dropped: by default an axis
whose values are all >= 0 cannot go below 0; tighter limits go in the model config under `limits: {axis: [lo, hi]}`
(null = unbounded). An edge whose extension yields no new value (e.g. 0 lower edge) counts as "bounded", not open.
"""

from __future__ import annotations

import itertools
import json
import math
from typing import Any

import numpy as np


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x is not None and math.isfinite(x)


def numeric_values(values: list[Any]) -> list[float]:
    return sorted({v for v in values if _is_num(v)})


def _round(x: float, integer: bool) -> float | int:
    return int(round(x)) if integer else float(f"{x:.3g}")


def extend_axis(values: list[Any], side: str, limits: tuple[float | None, float | None] | None = None) -> list[Any]:
    """Two new values past the `side` ("low"/"high") edge of an ordered axis (limits respected, may be empty)."""
    v = numeric_values(values)
    if len(v) < 2:
        return []
    integer = all(isinstance(x, int) for x in v)
    lo, hi = limits if limits else (0.0 if v[0] >= 0 else None, None)
    if len(v) >= 3 and v[0] > 0:
        r = (v[-1] / v[0]) ** (1 / (len(v) - 1))
        new = [v[-1] * r, v[-1] * r * r] if side == "high" else [v[0] / r, v[0] / (r * r)]
    else:
        d = (v[-1] - v[0]) / (len(v) - 1)
        new = [v[-1] + d, v[-1] + 2 * d] if side == "high" else [v[0] - d, v[0] - 2 * d]
    out = []
    for x in new:
        x = _round(x, integer)
        if (lo is not None and x < lo) or (hi is not None and x > hi) or x in v or x in out:
            continue
        if integer and lo is None and x < 0:
            continue
        out.append(x)
    return out


def edge_axes(tried: dict[str, list[Any]], selected: dict[str, Any]) -> dict[str, str]:
    """Axes whose selected value is the min ("low") or max ("high") numeric value tried (axes with >= 2 values)."""
    out = {}
    for axis, values in tried.items():
        v = numeric_values(values)
        s = selected.get(axis)
        if len(v) < 2 or not _is_num(s):
            continue
        if s == v[0]:
            out[axis] = "low"
        elif s == v[-1]:
            out[axis] = "high"
    return out


def open_edges(tried: dict[str, list[Any]], selected: dict[str, Any], limits: dict[str, Any] | None = None
               ) -> dict[str, list[Any]]:
    """Edge axes that can still be extended -> their new values."""
    limits = limits or {}
    out = {}
    for axis, side in edge_axes(tried, selected).items():
        lim = tuple(limits[axis]) if axis in limits else None
        new = extend_axis(tried[axis], side, lim)  # type: ignore[arg-type]
        if new:
            out[axis] = new
    return out


def _key(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, default=str)


def round2_grid(grid: dict[str, list[Any]], fixed: dict[str, Any], selected: dict[str, Any],
                done: list[dict[str, Any]], limits: dict[str, Any] | None = None, max_trials: int = 12
                ) -> list[dict[str, Any]]:
    """Round-2 configurations (empty if no axis has an open edge)."""
    ext = open_edges(grid, selected, limits)
    if not ext:
        return []
    axes = {}
    for axis, values in grid.items():
        s = selected[axis]
        v = numeric_values(values)
        if axis in ext:
            inner = [x for x in v if x != s]
            neighbour = inner[-1] if s == v[-1] else inner[0]
            axes[axis] = sorted({neighbour, s, *ext[axis]})
        elif _is_num(s) and len(v) >= 2:
            i = v.index(s)
            axes[axis] = v[max(0, i - 1): i + 2]
        else:
            axes[axis] = [s]
    seen = {_key(d) for d in done}
    keys = list(axes)
    combos = [{**fixed, **dict(zip(keys, vals, strict=True))} for vals in itertools.product(*(axes[k] for k in keys))]
    combos = [c for c in combos if _key(c) not in seen]
    if len(combos) > max_trials:
        pick = np.random.default_rng(0).choice(len(combos), size=max_trials, replace=False)
        combos = [combos[i] for i in sorted(pick)]
    return combos
