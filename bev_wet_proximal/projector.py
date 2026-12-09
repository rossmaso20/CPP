"""Divergent-ray beam's-eye-view projection of proximal water-equivalent thickness (WET).

For every pixel of a BEV grid defined in the isocentre plane, a ray is cast from the (virtual)
source through the pixel centre, so the ray fans out with the beam divergence. Along each ray the
relative stopping power (RSP) is sampled from the CT and accumulated. For each structure the pixel
value is the WET accumulated from where the ray enters the CT volume to the most proximal point at
which the ray is inside that structure (i.e. the "front" of the structure, where the ray first
enters it). Pixels whose ray never intersects the structure are set to -1.

No jaws or MLC leaves are applied.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from .dicom_io import BeamAngle, StructureMask
from .geometry import bld_to_patient_matrix

NO_STRUCTURE = -1.0


@dataclass
class BEVGrid:
    """Pixel centres in the isocentre plane, IEC beam-limiting-device coordinates (mm)."""
    nu: int
    nv: int
    pixel_u: float
    pixel_v: float

    @classmethod
    def from_fov(cls, fov_u: float, fov_v: float, pixel_u: float, pixel_v: float | None = None):
        pixel_v = pixel_u if pixel_v is None else pixel_v
        return cls(int(round(fov_u / pixel_u)), int(round(fov_v / pixel_v)), pixel_u, pixel_v)

    @property
    def u(self) -> np.ndarray:   # column centres, ascending Xb
        return (np.arange(self.nu) - (self.nu - 1) / 2) * self.pixel_u

    @property
    def v(self) -> np.ndarray:   # internal row centres, ascending Yb
        return (np.arange(self.nv) - (self.nv - 1) / 2) * self.pixel_v


def _box_corners(lo, hi):
    return np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])


def project_angle(rsp: np.ndarray, ct_origin: np.ndarray, ct_affine: np.ndarray,
                  structures: list[StructureMask], angle: BeamAngle, grid: BEVGrid,
                  patient_position: str, step: float = 1.0, rsp_outside: float = 0.0,
                  samples_per_chunk: int = 4_000_000) -> dict[str, np.ndarray]:
    """Return {structure name: (nv, nu) float32 image}. Row 0 is +Yb (top of the BEV as seen
    from the source), column 0 is -Xb."""
    sad_x, sad_y = angle.sad
    M = bld_to_patient_matrix(angle.gantry, angle.collimator, angle.couch, patient_position)
    inv_aff = np.linalg.inv(ct_affine)
    G = inv_aff @ M                                   # BLD vector -> CT index delta
    o = inv_aff @ (angle.isocenter - ct_origin)       # isocentre in CT index space

    def index_to_bld(idx):                            # (N,3) index -> (N,3) BLD coords
        return (idx @ ct_affine.T + ct_origin - angle.isocenter) @ M

    # ---- sampling range along the beam axis (w = Zb, +w toward the source)
    nk, nr, nc = rsp.shape
    ct_corners = index_to_bld(_box_corners(np.full(3, -0.5), np.array([nk, nr, nc]) - 0.5))
    w_max = min(ct_corners[:, 2].max(), min(sad_x, sad_y) - 1.0)
    w_min = ct_corners[:, 2].min()
    nw = int(np.ceil((w_max - w_min) / step)) + 1
    w = w_max - step * np.arange(nw)                  # source side first

    u, v = grid.u, grid.v
    ds = step * np.sqrt(1.0 + (u[None, :] / sad_x) ** 2 + (v[:, None] / sad_y) ** 2)  # (nv, nu)

    # ---- per-structure pixel / depth windows from the divergent projection of its bounding box
    windows = []
    for s in structures:
        b = index_to_bld(s.bbox_corners_index())
        zb = b[:, 2]
        if zb.max() >= min(sad_x, sad_y) - 1e-6:
            iu, iv = (0, grid.nu), (0, grid.nv)
        else:
            pu = b[:, 0] * sad_x / (sad_x - zb)
            pv = b[:, 1] * sad_y / (sad_y - zb)
            iu = (int(np.floor((pu.min() - u[0]) / grid.pixel_u)) - 1,
                  int(np.ceil((pu.max() - u[0]) / grid.pixel_u)) + 2)
            iv = (int(np.floor((pv.min() - v[0]) / grid.pixel_v)) - 1,
                  int(np.ceil((pv.max() - v[0]) / grid.pixel_v)) + 2)
        iw = (int(np.floor((w_max - zb.max()) / step)) - 1,
              int(np.ceil((w_max - zb.min()) / step)) + 2)
        clip = lambda r, n: (max(r[0], 0), min(r[1], n))
        windows.append((clip(iu, grid.nu), clip(iv, grid.nv), clip(iw, nw)))

    images = {s.name: np.full((grid.nv, grid.nu), NO_STRUCTURE, dtype=np.float32) for s in structures}
    rows_per_chunk = max(1, samples_per_chunk // (grid.nu * nw))

    for a in range(0, grid.nv, rows_per_chunk):
        b_ = min(a + rows_per_chunk, grid.nv)
        need = [i for i, (iu, iv, iw) in enumerate(windows)
                if iv[0] < b_ and iv[1] > a and iu[1] > iu[0] and iw[1] > iw[0]]
        if not need:
            continue
        # columns that any structure needs in this chunk (BODY usually spans most of them)
        cu0 = min(windows[i][0][0] for i in need)
        cu1 = max(windows[i][0][1] for i in need)
        U = u[None, cu0:cu1, None]
        V = v[a:b_, None, None]
        W = w[None, None, :]
        xb = U * ((sad_x - W) / sad_x)
        yb = V * ((sad_y - W) / sad_y)
        K = o[0] + G[0, 0] * xb + G[0, 1] * yb + G[0, 2] * W
        R = o[1] + G[1, 0] * xb + G[1, 1] * yb + G[1, 2] * W
        C = o[2] + G[2, 0] * xb + G[2, 1] * yb + G[2, 2] * W
        shape = K.shape
        samp = map_coordinates(rsp, [K.ravel(), R.ravel(), C.ravel()], order=1, mode="constant",
                               cval=rsp_outside, prefilter=False).reshape(shape)
        # each sample represents a segment of length ds centred on it -> cumulative WET up to the
        # NEAR edge of that segment (exclusive cumulative sum: the sample's own segment is not
        # included), so the value at the first sample inside a structure is the WET to its front
        dsc = ds[a:b_, cu0:cu1, None]
        cum = (np.cumsum(samp, axis=2, dtype=np.float64) - samp) * dsc
        Ki, Ri, Ci = np.rint(K).astype(np.int32), np.rint(R).astype(np.int32), np.rint(C).astype(np.int32)

        for i in need:
            s = structures[i]
            (iu0, iu1), (iv0, iv1), (iw0, iw1) = windows[i]
            r0, r1 = max(iv0, a), min(iv1, b_)
            sub = (slice(r0 - a, r1 - a), slice(iu0 - cu0, iu1 - cu0), slice(iw0, iw1))
            sk = Ki[sub] - s.offset[0]
            sr = Ri[sub] - s.offset[1]
            sc = Ci[sub] - s.offset[2]
            mk, mr, mc = s.mask.shape
            inb = (sk >= 0) & (sk < mk) & (sr >= 0) & (sr < mr) & (sc >= 0) & (sc < mc)
            inside = s.mask[np.clip(sk, 0, mk - 1), np.clip(sr, 0, mr - 1), np.clip(sc, 0, mc - 1)] & inb
            hit = inside.any(axis=2)
            if not hit.any():
                continue
            first = np.argmax(inside, axis=2)             # most proximal (source-side) sample inside
            wet = np.take_along_axis(cum[sub], first[..., None], axis=2)[..., 0]
            images[s.name][r0:r1, iu0:iu1] = np.where(hit, wet, NO_STRUCTURE)

    return {k: np.ascontiguousarray(img[::-1]) for k, img in images.items()}
