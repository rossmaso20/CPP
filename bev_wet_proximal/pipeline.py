"""End-to-end pipeline: DICOM in -> per-beam, per-gantry-angle, per-structure WET images out."""
from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .dicom_io import (BeamAngle, discover, load_ct, load_density_overrides, load_plan_angles,
                       load_structures)
from .hu_to_rsp import hu_to_rsp, load_curve
from .projector import BEVGrid, project_angle

log = logging.getLogger(__name__)

_STATE: dict = {}


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", name).strip("_") or "unnamed"


def _angle_path(out_dir: Path, a: BeamAngle) -> tuple[Path, str]:
    beam_dir = out_dir / f"beam{a.beam_number:02d}_{_safe(a.beam_name)}"
    stem = f"cp{a.control_point:03d}_G{a.gantry:05.1f}_C{a.collimator:05.1f}_T{a.couch:05.1f}"
    return beam_dir, stem


def _init_worker(state: dict):
    _STATE.clear()
    _STATE.update(state)


def _run_one(a: BeamAngle) -> dict:
    st = _STATE
    t0 = time.perf_counter()
    imgs = project_angle(st["rsp"], st["origin"], st["affine"], st["structures"], a, st["grid"],
                         st["patient_position"], step=st["step"], rsp_outside=st["rsp_outside"])
    beam_dir, stem = _angle_path(st["out_dir"], a)
    names = {s.name: _safe(s.name) for s in st["structures"]}
    if st["fmt"] == "npz":
        beam_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(beam_dir / f"{stem}.npz", **{names[k]: v for k, v in imgs.items()})
    else:
        for k, v in imgs.items():
            d = beam_dir / names[k]
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{stem}.npy", v)
    if st["preview"]:
        from .preview import save_preview
        save_preview(imgs, st["grid"], a, beam_dir / "preview" / f"{stem}.png")
    stats = {k: (float(v.max()) if (v >= 0).any() else None) for k, v in imgs.items()}
    return {"beam": a.beam_number, "cp": a.control_point, "stem": stem,
            "seconds": time.perf_counter() - t0, "max_wet": stats}


def run(input_dir: Path | None, out_dir: Path, ct_dir: Path | None = None,
        rtstruct: Path | None = None, rtplan: Path | None = None,
        pixel: float = 1.0, fov: tuple[float, float] = (400.0, 400.0), step: float = 1.0,
        hu_curve: str | None = None, include: list[str] | None = None,
        exclude: list[str] | None = None, workers: int = 1, fmt: str = "npz",
        preview: bool = False, all_control_points: bool = False,
        beams: list[int] | None = None, max_angles: int | None = None,
        use_overrides: bool = True) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ct_files = rs_file = rp_file = None
    if input_dir is not None:
        ct_files, rs_file, rp_file = discover(input_dir)
    if ct_dir is not None:
        ct_files = [f for f in Path(ct_dir).rglob("*") if f.is_file()]
    rs_file = Path(rtstruct) if rtstruct else rs_file
    rp_file = Path(rtplan) if rtplan else rp_file

    log.info("Loading CT (%d files)", len(ct_files))
    ct = load_ct(ct_files)
    log.info("CT %s voxels, position %s", ct.hu.shape, ct.patient_position)
    structures = load_structures(rs_file, ct, include, exclude)
    if not structures:
        raise ValueError("No usable structures")
    log.info("Structures: %s", [s.name for s in structures])
    angles, plan_for = load_plan_angles(rp_file, unique=not all_control_points)
    if plan_for and ct.frame_of_reference and plan_for != ct.frame_of_reference:
        log.warning("Plan frame of reference differs from CT frame of reference!")
    if beams:
        angles = [a for a in angles if a.beam_number in beams]
    if max_angles:
        angles = angles[:max_angles]
    log.info("%d beam angles to process", len(angles))

    curve = load_curve(hu_curve)
    rsp = hu_to_rsp(ct.hu, curve)
    rsp_air = float(np.interp(-1000.0, curve[:, 0], curve[:, 1]))

    overrides_applied = {}
    if use_overrides:
        ov = load_density_overrides(rs_file)
        if ov:
            ov_structs = load_structures(rs_file, ct, include=list(ov))
            # largest first, so overrides of smaller (nested) structures take precedence
            for s in sorted(ov_structs, key=lambda s: -int(s.mask.sum())):
                prop, val = ov[s.name]
                k0, r0, c0 = s.offset
                sk, sr, sc = s.mask.shape
                rsp[k0:k0 + sk, r0:r0 + sr, c0:c0 + sc][s.mask] = val
                overrides_applied[s.name] = {"property": prop, "value": val}
                log.info("Density override: %s %s = %.4f (used as RSP)", s.name, prop, val)
    grid = BEVGrid.from_fov(fov[0], fov[1], pixel)

    state = dict(rsp=rsp, origin=ct.origin, affine=ct.affine, structures=structures, grid=grid,
                 patient_position=ct.patient_position, step=step, rsp_outside=rsp_air,
                 out_dir=out_dir, fmt=fmt, preview=preview)

    results = []
    t0 = time.perf_counter()
    if workers <= 1:
        _init_worker(state)
        for i, a in enumerate(angles):
            results.append(_run_one(a))
            log.info("[%d/%d] %s  %.1fs", i + 1, len(angles), results[-1]["stem"], results[-1]["seconds"])
    else:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(state,)) as ex:
            futs = [ex.submit(_run_one, a) for a in angles]
            for i, f in enumerate(as_completed(futs)):
                results.append(f.result())
                log.info("[%d/%d] %s", i + 1, len(angles), results[-1]["stem"])
    log.info("Done in %.1fs", time.perf_counter() - t0)

    manifest = {
        "description": "Beam's-eye-view proximal water-equivalent thickness (mm) per structure. "
                       "Value = WET from CT entry to the most proximal point of the structure (where "
                       "the divergent ray through each pixel first enters it); -1 = ray does not "
                       "hit the structure. No jaw/MLC collimation applied.",
        "wet_edge": "proximal",
        "image_convention": "array[row, col]; row 0 = +Yb (BEV top, toward gantry at collimator 0), "
                            "col 0 = -Xb; pixel coordinates given at the isocentre plane (mm).",
        "inputs": {"ct": str(ct_files[0].parent), "rtstruct": str(rs_file), "rtplan": str(rp_file)},
        "patient_position": ct.patient_position,
        "grid": {"nu": grid.nu, "nv": grid.nv, "pixel_mm": [grid.pixel_u, grid.pixel_v],
                 "u_mm": grid.u.tolist(), "v_mm_rows": grid.v[::-1].tolist()},
        "ray_step_mm": step,
        "hu_to_rsp_curve": curve.tolist(),
        "density_overrides": overrides_applied,
        "structures": [{"name": s.name, "key": _safe(s.name), "roi_number": s.number,
                        "type": s.interpreted_type} for s in structures],
        "format": fmt,
        "angles": [],
    }
    by_key = {(r["beam"], r["cp"]): r for r in results}
    for a in angles:
        beam_dir, stem = _angle_path(out_dir, a)
        d = asdict(a)
        d["isocenter"] = a.isocenter.tolist()
        d["file"] = str((beam_dir / f"{stem}.npz").relative_to(out_dir)) if fmt == "npz" else \
            str(beam_dir.relative_to(out_dir))
        d["stem"] = stem
        d["max_wet_mm"] = by_key[(a.beam_number, a.control_point)]["max_wet"]
        manifest["angles"].append(d)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return out_dir
