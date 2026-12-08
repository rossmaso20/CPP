# bev_wet — beam's-eye-view distal WET images

For every gantry angle (control point) of every treatment beam in an RT plan, and every structure in
the RTSTRUCT, produce a 2-D image in the beam's-eye view where each pixel holds the
**water-equivalent thickness (mm) from where the ray enters the CT to the back (most distal point)
of that structure**, or **-1** if the ray through that pixel never intersects the structure.

* Rays are divergent: one ray from the (virtual) source through each pixel centre of a grid defined
  in the isocentre plane, so structure membership and path length both include beam divergence.
* No jaws / MLC are applied.
* Works for any CT + RTSTRUCT + RTPLAN/RTIONPLAN in a shared frame of reference: static beams,
  arcs (one image set per unique gantry angle), collimator and couch rotation, and patient
  positions HFS/HFP/FFS/FFP/HFDL/HFDR/FFDL/FFDR. Ion plans use separate X/Y virtual SADs.

## Usage

```powershell
python -m bev_wet --input C:\dev\CPPP-IMRT --out output\CPPP-IMRT --preview
# or explicitly
python -m bev_wet --ct <ct dir> --rtstruct RS.dcm --rtplan RP.dcm --out <dir>
```

Useful options: `--pixel 1` (mm at isocentre), `--fov 400 400` (mm), `--step 1` (ray sampling, mm),
`--hu-curve calib.csv` (HU,RSP columns), `--structures PTV Rectum`, `--exclude Couch`,
`--beams 1 2`, `--format npy` (one file per structure per angle), `--workers N`,
`--ignore-overrides`, `--preview` (PNG quick-looks).

## Output

```
<out>/manifest.json                       grid, conventions, curve, every angle's metadata
<out>/beam01_<name>/cp000_G181.0_C000.0_T000.0.npz   one float32 (nv, nu) array per structure
<out>/beam01_<name>/preview/*.png        (with --preview)
```

```python
import numpy as np, json
m = json.load(open("output/CPPP-IMRT/manifest.json"))
img = np.load("output/CPPP-IMRT/" + m["angles"][0]["file"])["Center"]
```

Image convention: `array[row, col]`, row 0 = +Yb (top of the BEV viewed from the source), col 0 = -Xb.
Pixel coordinates at the isocentre plane are in `manifest["grid"]["u_mm"]` / `["v_mm_rows"]`.

## Analysis notebook

`analyze_bev_wet.ipynb` loads any output directory (set `OUT_DIR` in the first cell) and provides:
all-structure views at a gantry angle (with an ipywidgets slider if installed), per-angle metrics
(footprint area, min/mean/max/p95 WET) vs gantry as line and polar plots, a central-row sinogram,
profiles, WET histograms, footprint overlays, an opposed-beam QA check, and CSV/GIF export.

## Physics / modelling notes

* HU → RSP uses a piecewise-linear curve. The built-in curve is **generic**; supply your own
  scanner calibration with `--hu-curve` for quantitative work.
* RTSTRUCT density overrides (`REL_ELEC_DENSITY` / `REL_MASS_DENSITY`) are applied and their value
  is used directly as RSP (larger structures first, so nested overrides win). The CPPP phantom CT is
  blank (all -1000 HU) and relies on the BODY override (ρe = 1.0034).
* Structures are rasterised on the CT grid (even-odd rule for holes); membership along a ray uses
  the nearest voxel, so the distal edge is accurate to roughly a voxel (larger at grazing incidence).
* WET accumulates from where the ray enters the CT volume (air contributes ~0.001/mm, couch is
  included if it is in the CT).

## Tests

`tests/test_synthetic.py` compares against analytic divergent-ray results (water slab with an
off-centre sphere) at several gantry/collimator/couch angles and patient positions, and checks IEC
direction conventions. Run with `python -m pytest tests` (pytest must be installed).
