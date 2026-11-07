"""Periodic display coordinates for phase-distribution windows around zero."""

import math

import numpy as np


def validate_phase_window(window):
    low, high = map(float, window)
    if not (
        math.isfinite(low)
        and math.isfinite(high)
        and -1 <= low < high <= 2
        and high - low <= 2 + 1e-12
    ):
        raise ValueError(
            "--phase-window must satisfy -1 <= LOW < HIGH <= 2 and span at most two phase periods"
        )
    return low, high


class PhaseAxisView:
    """Repeat complete periods for drawing; leave all source arrays untouched."""

    def __init__(self, edges, centers, window):
        self.window = validate_phase_window(window)
        self.offsets = tuple(
            range(math.floor(self.window[0]), math.ceil(self.window[1]))
        )
        self.edges = np.r_[
            np.concatenate([edges[:-1] + offset for offset in self.offsets]),
            edges[-1] + self.offsets[-1],
        ]
        self.centers = np.concatenate([centers + offset for offset in self.offsets])
        self.smooth_x = np.r_[
            centers[-1] + self.offsets[0] - 1,
            self.centers,
            centers[0] + self.offsets[-1] + 1,
        ]

    def repeat(self, values):
        return np.tile(values, len(self.offsets))

    def wrap(self, values):
        return np.r_[values[-1], self.repeat(values), values[0]]
