"""Compatibility adapter for the former four-KB4 Ceres interface."""

from camcal.ceres_backend import Prior, View
from camcal.ceres_backend import optimize as _optimize

__all__ = ["Prior", "View", "optimize"]


def optimize(rows, initial, joint, learn, sigma, pack):
    return _optimize(
        rows, initial, ["fisheye"] * len(initial[0]), joint, joint, learn, sigma if joint else None
    )
