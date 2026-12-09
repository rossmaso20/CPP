"""Command-line entry point:  python -m bev_wet_proximal --input <dicom dir> --out <output dir>"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from .pipeline import run


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="bev_wet_proximal",
        description="Per-structure beam's-eye-view proximal water-equivalent-thickness images for "
                    "every gantry angle of a plan (divergent rays, no MLC/jaws).")
    src = p.add_argument_group("inputs (either --input, or --ct/--rtstruct/--rtplan; explicit flags override)")
    src.add_argument("--input", type=Path, help="Directory searched recursively for CT, RTSTRUCT, RTPLAN")
    src.add_argument("--ct", type=Path, help="Directory containing the CT series")
    src.add_argument("--rtstruct", type=Path)
    src.add_argument("--rtplan", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pixel", type=float, default=1.0, help="BEV pixel size at isocentre, mm (default 1)")
    p.add_argument("--fov", type=float, nargs=2, default=(400.0, 400.0), metavar=("X", "Y"),
                   help="BEV field of view at isocentre, mm (default 400 400)")
    p.add_argument("--step", type=float, default=1.0, help="Ray sampling step along beam axis, mm (default 1)")
    p.add_argument("--hu-curve", help="CSV with columns HU,RSP (default: generic built-in curve)")
    p.add_argument("--ignore-overrides", action="store_true",
                   help="Ignore RTSTRUCT relative-density overrides (default: apply them as RSP)")
    p.add_argument("--structures", nargs="+", help="Only these structure names (case-insensitive)")
    p.add_argument("--exclude", nargs="+", help="Skip these structure names")
    p.add_argument("--beams", type=int, nargs="+", help="Only these beam numbers")
    p.add_argument("--all-control-points", action="store_true",
                   help="Keep duplicate control points (default: one image set per unique angle)")
    p.add_argument("--max-angles", type=int, help="Process only the first N angles (testing)")
    p.add_argument("--format", choices=["npz", "npy"], default="npz",
                   help="npz: one file per angle with an array per structure; npy: one file per structure per angle")
    p.add_argument("--preview", action="store_true", help="Also write PNG quick-looks")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    if a.input is None and not (a.ct and a.rtstruct and a.rtplan):
        p.error("give --input, or all of --ct, --rtstruct and --rtplan")
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    run(a.input, a.out, a.ct, a.rtstruct, a.rtplan, pixel=a.pixel, fov=tuple(a.fov), step=a.step,
        hu_curve=a.hu_curve, include=a.structures, exclude=a.exclude, workers=a.workers,
        fmt=a.format, preview=a.preview, all_control_points=a.all_control_points,
        beams=a.beams, max_angles=a.max_angles, use_overrides=not a.ignore_overrides)


if __name__ == "__main__":
    main()
