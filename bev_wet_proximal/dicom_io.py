"""Loading of CT series, RTSTRUCT and RTPLAN / RTIONPLAN into plain numpy structures."""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from skimage.draw import polygon as fill_polygon

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- CT
@dataclass
class CTVolume:
    hu: np.ndarray            # (nk, nr, nc) float32, indexed [slice, row, column]
    origin: np.ndarray        # patient position (mm) of voxel centre [0, 0, 0]
    affine: np.ndarray        # 3x3, columns = patient-space step for +1 in (k, r, c)
    frame_of_reference: str
    patient_position: str

    @property
    def inv_affine(self) -> np.ndarray:
        return np.linalg.inv(self.affine)

    def patient_to_index(self, pts: np.ndarray) -> np.ndarray:
        """(N,3) patient mm -> (N,3) continuous (k, r, c) voxel indices."""
        return (pts - self.origin) @ self.inv_affine.T

    def index_to_patient(self, idx: np.ndarray) -> np.ndarray:
        return idx @ self.affine.T + self.origin


def load_ct(files: list[Path]) -> CTVolume:
    dss = [pydicom.dcmread(f) for f in files]
    dss = [d for d in dss if d.get("Modality") == "CT"]
    if not dss:
        raise ValueError("No CT images found")
    frs = {d.FrameOfReferenceUID for d in dss}
    sers = {d.SeriesInstanceUID for d in dss}
    if len(sers) > 1:
        raise ValueError(f"Multiple CT series found ({len(sers)}); pass a single series")
    iop = np.asarray(dss[0].ImageOrientationPatient, dtype=float)
    row_dir, col_dir = iop[:3], iop[3:]           # +column index, +row index
    normal = np.cross(row_dir, col_dir)
    dss.sort(key=lambda d: float(np.dot(normal, np.asarray(d.ImagePositionPatient, float))))
    pos = np.array([d.ImagePositionPatient for d in dss], dtype=float)
    dists = pos @ normal
    gaps = np.diff(dists)
    if len(dss) > 1:
        if np.any(gaps <= 0) or np.ptp(gaps) > 1e-3 * max(1.0, np.mean(gaps)) + 1e-3:
            raise ValueError(f"CT slices are not uniformly spaced (gaps {np.unique(np.round(gaps, 3))})")
        dz = float(np.mean(gaps))
    else:
        dz = float(dss[0].get("SliceThickness", 1.0))
    dr, dc = (float(x) for x in dss[0].PixelSpacing)  # row spacing, column spacing
    affine = np.column_stack([normal * dz, col_dir * dr, row_dir * dc])

    hu = np.empty((len(dss), int(dss[0].Rows), int(dss[0].Columns)), dtype=np.float32)
    for i, d in enumerate(dss):
        slope = float(d.get("RescaleSlope", 1.0))
        intercept = float(d.get("RescaleIntercept", 0.0))
        hu[i] = d.pixel_array.astype(np.float32) * slope + intercept

    return CTVolume(
        hu=hu,
        origin=pos[0],
        affine=affine,
        frame_of_reference=frs.pop() if len(frs) == 1 else "",
        patient_position=str(dss[0].get("PatientPosition", "HFS")),
    )


# --------------------------------------------------------------------- RTSTRUCT
@dataclass
class StructureMask:
    name: str
    number: int
    mask: np.ndarray          # bool, cropped to bounding box
    offset: np.ndarray        # (k0, r0, c0) of mask[0,0,0] in CT index space
    interpreted_type: str = ""

    def bbox_corners_index(self) -> np.ndarray:
        """8 corners (continuous index space, voxel edges) of the cropped mask."""
        lo = self.offset - 0.5
        hi = self.offset + np.array(self.mask.shape) - 0.5
        return np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])


def load_structures(rs_file: Path, ct: CTVolume, include: list[str] | None = None,
                    exclude: list[str] | None = None) -> list[StructureMask]:
    rs = pydicom.dcmread(rs_file)
    if getattr(rs, "Modality", "") != "RTSTRUCT":
        raise ValueError(f"{rs_file} is not an RTSTRUCT")
    names = {int(r.ROINumber): str(r.ROIName) for r in rs.StructureSetROISequence}
    rs_for = {int(r.ROINumber): str(r.get("ReferencedFrameOfReferenceUID", ""))
              for r in rs.StructureSetROISequence}
    types = {int(o.ReferencedROINumber): str(o.get("RTROIInterpretedType", ""))
             for o in rs.get("RTROIObservationsSequence", [])}
    inc = {n.lower() for n in include} if include else None
    exc = {n.lower() for n in exclude} if exclude else set()
    nk, nr, nc = ct.hu.shape

    out = []
    for rc in rs.ROIContourSequence:
        num = int(rc.ReferencedROINumber)
        name = names.get(num, f"ROI_{num}")
        if (inc is not None and name.lower() not in inc) or name.lower() in exc:
            continue
        if ct.frame_of_reference and rs_for.get(num) and rs_for[num] != ct.frame_of_reference:
            warnings.warn(f"Structure '{name}' frame of reference differs from the CT")
        vol = np.zeros(ct.hu.shape, dtype=bool)
        n_used = 0
        for c in rc.get("ContourSequence", []):
            if c.ContourGeometricType != "CLOSED_PLANAR":
                continue
            pts = np.asarray(c.ContourData, dtype=float).reshape(-1, 3)
            idx = ct.patient_to_index(pts)
            k = int(np.rint(np.mean(idx[:, 0])))
            if np.ptp(idx[:, 0]) > 0.5:
                warnings.warn(f"'{name}': contour not parallel to CT slices; using mean slice")
            if not 0 <= k < nk:
                continue
            rr, cc = fill_polygon(idx[:, 1], idx[:, 2], shape=(nr, nc))
            sl = np.zeros((nr, nc), dtype=bool)
            sl[rr, cc] = True
            if not sl.any():  # contour smaller than a voxel: mark its vertices
                r_i = np.clip(np.rint(idx[:, 1]).astype(int), 0, nr - 1)
                c_i = np.clip(np.rint(idx[:, 2]).astype(int), 0, nc - 1)
                sl[r_i, c_i] = True
            vol[k] ^= sl          # even-odd rule -> holes / keyholes handled
            n_used += 1
        if n_used == 0 or not vol.any():
            log.info("Skipping structure '%s' (no closed planar contours on the CT grid)", name)
            continue
        nz = np.nonzero(vol)
        lo = np.array([a.min() for a in nz])
        hi = np.array([a.max() for a in nz]) + 1
        out.append(StructureMask(
            name=name, number=num,
            mask=vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].copy(),
            offset=lo, interpreted_type=types.get(num, ""),
        ))
    return out


_OVERRIDE_PROPS = ("REL_ELEC_DENSITY", "REL_MASS_DENSITY")


def load_density_overrides(rs_file: Path) -> dict[str, tuple[str, float]]:
    """{ROI name: (property, value)} for ROIs with a relative-density override
    (RTROIObservations > ROIPhysicalPropertiesSequence), e.g. Eclipse 'assigned HU/density'."""
    rs = pydicom.dcmread(rs_file)
    names = {int(r.ROINumber): str(r.ROIName) for r in rs.StructureSetROISequence}
    out = {}
    for o in rs.get("RTROIObservationsSequence", []):
        for p in o.get("ROIPhysicalPropertiesSequence", []):
            prop = str(p.ROIPhysicalProperty)
            if prop in _OVERRIDE_PROPS:
                out[names.get(int(o.ReferencedROINumber), "")] = (prop, float(p.ROIPhysicalPropertyValue))
            else:
                log.debug("Ignoring ROI physical property %s", prop)
    out.pop("", None)
    return out


# ----------------------------------------------------------------------- RTPLAN
@dataclass
class BeamAngle:
    beam_number: int
    beam_name: str
    control_point: int
    gantry: float
    collimator: float
    couch: float
    isocenter: np.ndarray
    sad: tuple[float, float]          # (SAD_x, SAD_y) in mm; equal for photons/electrons
    radiation_type: str = ""
    extra: dict = field(default_factory=dict)


def load_plan_angles(rp_file: Path, unique: bool = True,
                     include_setup: bool = False) -> tuple[list[BeamAngle], str]:
    """One BeamAngle per control point carrying gantry/collimator/couch/isocentre forward
    (DICOM only repeats attributes that change). With unique=True, consecutive duplicates
    of (gantry, collimator, couch, isocentre) within a beam are dropped, so a static beam
    yields one entry and an arc yields one per gantry angle."""
    rp = pydicom.dcmread(rp_file)
    if "IonBeamSequence" in rp:
        beams, cp_key = rp.IonBeamSequence, "IonControlPointSequence"
    elif "BeamSequence" in rp:
        beams, cp_key = rp.BeamSequence, "ControlPointSequence"
    else:
        raise ValueError(f"{rp_file} has no BeamSequence / IonBeamSequence")

    out: list[BeamAngle] = []
    for b in beams:
        if not include_setup and str(b.get("TreatmentDeliveryType", "TREATMENT")) != "TREATMENT":
            continue
        if "VirtualSourceAxisDistances" in b:
            sad = tuple(float(x) for x in b.VirtualSourceAxisDistances)
        else:
            s = float(b.get("SourceAxisDistance", 1000.0))
            sad = (s, s)
        g = c = t = None
        iso = None
        seen = set()
        for i, cp in enumerate(b.get(cp_key, [])):
            g = float(cp.GantryAngle) if "GantryAngle" in cp else g
            c = float(cp.BeamLimitingDeviceAngle) if "BeamLimitingDeviceAngle" in cp else c
            t = float(cp.PatientSupportAngle) if "PatientSupportAngle" in cp else t
            if "IsocenterPosition" in cp:
                iso = np.asarray(cp.IsocenterPosition, dtype=float)
            if g is None or iso is None:
                raise ValueError(f"Beam {b.BeamNumber}: first control point lacks gantry/isocentre")
            key = (round(g, 3), round(c or 0.0, 3), round(t or 0.0, 3), *np.round(iso, 3))
            if unique and key in seen:
                continue
            seen.add(key)
            out.append(BeamAngle(
                beam_number=int(b.BeamNumber), beam_name=str(b.get("BeamName", "")),
                control_point=i, gantry=g, collimator=c or 0.0, couch=t or 0.0,
                isocenter=iso.copy(), sad=sad, radiation_type=str(b.get("RadiationType", "")),
            ))
    return out, str(rp.get("FrameOfReferenceUID", ""))


# --------------------------------------------------------------------- discovery
def discover(input_dir: Path) -> tuple[list[Path], Path, Path]:
    """Find CT slices, one RTSTRUCT and one RTPLAN/RTIONPLAN under a directory tree."""
    ct, rs, rp = [], [], []
    for f in sorted(Path(input_dir).rglob("*")):
        if not f.is_file():
            continue
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True, specific_tags=["Modality"])
        except Exception:
            continue
        m = ds.get("Modality")
        if m == "CT":
            ct.append(f)
        elif m == "RTSTRUCT":
            rs.append(f)
        elif m in ("RTPLAN", "RTIONPLAN"):
            rp.append(f)
    for label, lst in (("CT", ct), ("RTSTRUCT", rs), ("RTPLAN", rp)):
        if not lst:
            raise FileNotFoundError(f"No {label} found under {input_dir}")
    if len(rs) > 1 or len(rp) > 1:
        raise ValueError(f"Found {len(rs)} RTSTRUCT and {len(rp)} RTPLAN files; "
                         "pass --rtstruct / --rtplan explicitly")
    return ct, rs[0], rp[0]
