"""IEC 61217 geometry: beam-limiting-device (BEV) coordinates <-> DICOM patient coordinates.

Coordinate systems
------------------
DICOM patient (p):   +x patient left, +y patient posterior, +z patient superior.
IEC patient support (s): coordinates of the patient on the couch.
IEC fixed (f):       +X right when facing the gantry from the couch foot, +Y toward the gantry,
                     +Z up.
IEC gantry (g):      fixed rotated by gantry angle about +Y. +Zg points from isocentre to source.
IEC beam-limiting device (b): gantry rotated by collimator angle about +Zg.
                     The BEV image plane is (Xb, Yb) at the isocentre.

All IEC rotations are positive by the right-hand rule about the positive axis
(gantry about Yf, collimator about Zg, couch about Zf).
"""
from __future__ import annotations

import numpy as np

# v_s = P @ v_p  (patient-axis vector expressed in IEC patient-support axes)
_PATIENT_POSITION = {
    "HFS": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "HFP": [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
    "FFS": [[-1, 0, 0], [0, 0, -1], [0, -1, 0]],
    "FFP": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
    "HFDL": [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
    "HFDR": [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    "FFDL": [[0, 1, 0], [0, 0, -1], [-1, 0, 0]],
    "FFDR": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
}


def patient_position_matrix(position: str) -> np.ndarray:
    try:
        return np.asarray(_PATIENT_POSITION[position.upper()], dtype=float)
    except KeyError:
        raise ValueError(
            f"Unsupported PatientPosition '{position}'. Supported: {sorted(_PATIENT_POSITION)}"
        ) from None


def _rot_y(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def bld_to_patient_matrix(gantry: float, collimator: float, couch: float,
                          patient_position: str = "HFS") -> np.ndarray:
    """3x3 rotation M with v_patient = M @ v_bld (vectors relative to the isocentre)."""
    P = patient_position_matrix(patient_position)
    return P.T @ _rot_z(couch).T @ _rot_y(gantry) @ _rot_z(collimator)
