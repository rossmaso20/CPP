"""HU -> relative stopping power (RSP, i.e. water-equivalent ratio) conversion.

The default curve is a GENERIC approximate stoichiometric-style curve. For anything quantitative,
supply your own scanner/protocol calibration via a two-column CSV (HU, RSP).
"""
from __future__ import annotations

import numpy as np

DEFAULT_CURVE = np.array([
    # HU,     RSP
    [-1000.0, 0.00106],   # air
    [-800.0, 0.20],       # lung (inflated)
    [-500.0, 0.50],
    [-120.0, 0.93],       # adipose
    [-80.0, 0.96],
    [0.0, 1.00],          # water
    [40.0, 1.04],         # soft tissue / muscle
    [100.0, 1.07],
    [300.0, 1.18],        # cancellous bone
    [1000.0, 1.55],       # cortical bone
    [2000.0, 2.10],
    [3071.0, 2.60],
])


def load_curve(path: str | None) -> np.ndarray:
    if path is None:
        return DEFAULT_CURVE
    curve = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    if curve.shape[1] != 2:
        raise ValueError(f"{path}: expected two columns (HU, RSP)")
    curve = curve[np.argsort(curve[:, 0])]
    return curve


def hu_to_rsp(hu: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation, clamped at the curve ends."""
    return np.interp(hu, curve[:, 0], curve[:, 1]).astype(np.float32)
