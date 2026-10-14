"""Interval-window filter strategy: ``start_attr >= x AND end_attr < y``.

The attributes are fixed by the query block. Only the window moves. x is the
start value of a random row. y is the k-th smallest end value among rows
starting at or after x, so the window holds k rows. k is log-uniform over
the selectivity band. Both bounds are emitted as two-sided "range" filters
with a sentinel on the open side.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Open-side sentinels, in epoch seconds: 1970-01-01 and 2100-01-01. Both are
# outside every value in the dataset after NA filling.
FAR_PAST = 0
FAR_FUTURE = 4_102_444_800

# Rows examined past the anchor when placing y, as a multiple of k. Doubled
# when the slice is too short.
SLICE_FACTOR = 4
SLICE_MIN = 1000


def _epoch_seconds(series: pd.Series) -> np.ndarray:
    """A datetime or numeric column as int64 epoch seconds (NA -> -1)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        out = series.to_numpy().astype("datetime64[s]").astype(np.int64)
        out[pd.isna(series).to_numpy()] = -1
        return out
    return series.to_numpy().astype(np.int64)


class IntervalWindowFilterGenerator:
    def __init__(self, df: pd.DataFrame, start_attr: str, end_attr: str):
        self.start_attr = start_attr
        self.end_attr = end_attr
        start = _epoch_seconds(df[start_attr])
        end = _epoch_seconds(df[end_attr])
        order = np.argsort(start, kind="stable")
        self._start = start[order]   # start values, ascending
        self._end = end[order]       # end value of the row at each position
        self._n = len(order)

    def generate(self, target_selectivity_percent: dict,
                 rng: np.random.Generator) -> list[dict]:
        lo = target_selectivity_percent["lo"] / 100.0
        hi = target_selectivity_percent["hi"] / 100.0
        target = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        k = max(1, int(round(target * self._n)))
        if k >= self._n:
            raise ValueError("target selectivity selects the whole dataset")

        # Random anchor row, far enough from the end that k rows follow.
        anchor = int(rng.integers(0, self._n - k))
        x = int(self._start[anchor])
        # Rows sharing x's start value count too (start >= x). Move the anchor
        # to the first row of that run.
        anchor = int(np.searchsorted(self._start, x, side="left"))

        m = max(SLICE_MIN, SLICE_FACTOR * k)
        while True:
            stop = min(self._n, anchor + m)
            ends = np.sort(self._end[anchor:stop])
            if k <= len(ends):
                y = int(ends[k - 1]) + 1     # end < y admits k rows
                # Rows past the slice start at or after its last start value. If y
                # is at or below that, none of them end before y.
                if y <= int(self._start[stop - 1]) or stop == self._n:
                    break
            if stop == self._n:
                raise ValueError("not enough rows after the anchor")
            m *= 2
        if y <= x:
            y = x + 1
        return [
            {"attr": self.start_attr, "op": "range", "lo": x, "hi": FAR_FUTURE},
            {"attr": self.end_attr, "op": "range", "lo": FAR_PAST, "hi": y},
        ]


# One generator per (dataframe, attribute pair), built on first use. The
# dataframe is kept for the run, so id(df) is a stable key.
_generators: dict[tuple[int, str, str], IntervalWindowFilterGenerator] = {}


def interval_window_generator(df: pd.DataFrame,
                              window: dict) -> IntervalWindowFilterGenerator:
    key = (id(df), window["start_attr"], window["end_attr"])
    gen = _generators.get(key)
    if gen is None:
        gen = IntervalWindowFilterGenerator(df, window["start_attr"],
                                            window["end_attr"])
        _generators[key] = gen
    return gen
