# bev_wet_proximal — beam's-eye-view proximal WET images

The proximal-edge counterpart of `bev_wet`. Inputs, options, geometry and output layout are
identical; only the edge of the structure that the WET is measured to differs.

For every gantry angle (control point) of every treatment beam in an RT plan, and every structure in
the RTSTRUCT, produce a 2-D image in the beam's-eye view where each pixel holds the
**water-equivalent thickness (mm) from where the ray enters the CT to the front (most proximal point)
of that structure**, i.e. where the ray first enters it, or **-1** if the ray through that pixel
never intersects the structure.

| | `bev_wet` (distal) | `bev_wet_proximal` |
|---|---|---|
| Pixel value | WET to the last sample inside the structure, including that sample's segment | WET to the first sample inside the structure, excluding that sample's segment |
| Effective edge | half a step beyond the last inside sample | half a step before the first inside sample |
| BODY / EXTERNAL | full water path through the patient | ≈ air in front of the patient (close to 0) |

For the same ray and structure, `distal − proximal` is the WET thickness of the structure along the
ray (including any gaps the ray crosses between its first and last pass through the structure).

* Rays are divergent: one ray from the (virtual) source through each pixel centre of a grid defined
  in the isocentre plane, so structure membership and path length both include beam divergence.
* No jaws / MLC are applied.
* Works for any CT + RTSTRUCT + RTPLAN/RTIONPLAN in a shared frame of reference: static beams,
  arcs (one image set per unique gantry angle), collimator and couch rotation, and patient
  positions HFS/HFP/FFS/FFP/HFDL/HFDR/FFDL/FFDR. Ion plans use separate X/Y virtual SADs.

## Usage

Run from this directory:

```powershell
python -m bev_wet_proximal --input C:\dev\CPPP-IMRT --out output\CPPP-IMRT --preview
# or explicitly
python -m bev_wet_proximal --ct <ct dir> --rtstruct RS.dcm --rtplan RP.dcm --out <dir>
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

Same layout and conventions as `bev_wet`. The manifest has one extra field, `"wet_edge": "proximal"`.

```python
import numpy as np, json
m = json.load(open("output/CPPP-IMRT/manifest.json"))
img = np.load("output/CPPP-IMRT/" + m["angles"][0]["file"])["Center"]
```

Image convention: `array[row, col]`, row 0 = +Yb (top of the BEV viewed from the source), col 0 = -Xb.
Pixel coordinates at the isocentre plane are in `manifest["grid"]["u_mm"]` / `["v_mm_rows"]`.

## Analysis notebooks

* `analyze_bev_wet_proximal.ipynb`: the original analysis notebook, adapted to proximal output.
* `analyze_bev_wet_proximal_v2.ipynb`: the v2 layout (focus structures, overview heatmaps,
  small multiples, compact image grids), adapted to proximal output.

Both replace the distal notebook's opposed-beam QA (which only holds for a full path through a
structure) with proximal QA:

* the BODY/external proximal WET should be only the air in front of the patient (≈ 0 mm), and
* if a `bev_wet` (distal) output of the same case and grid is available (`DISTAL_DIR`),
  `proximal ≤ distal` must hold for every pixel, and `distal − proximal` is shown as the structure's
  WET thickness along each ray.

## Physics / modelling notes

* HU → RSP uses a piecewise-linear curve. The built-in curve is **generic**; supply your own
  scanner calibration with `--hu-curve` for quantitative work.
* RTSTRUCT density overrides (`REL_ELEC_DENSITY` / `REL_MASS_DENSITY`) are applied and their value
  is used directly as RSP (larger structures first, so nested overrides win).
* Structures are rasterised on the CT grid (even-odd rule for holes); membership along a ray uses
  the nearest voxel, so the proximal edge is accurate to roughly a voxel (larger at grazing incidence).
* WET accumulates from where the ray enters the CT volume (air contributes ~0.001/mm, couch is
  included if it is in the CT).

## Tests

`tests/test_synthetic.py` compares against analytic divergent-ray results (water slab with an
off-centre sphere: water path from the slab surface to where each ray enters the sphere) at several
gantry/collimator/couch angles and patient positions, and checks IEC direction conventions. Run with
`python -m pytest tests` from this directory (pytest must be installed).
