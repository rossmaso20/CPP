"""Optional PNG quick-look of the WET images for one beam angle."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_preview(imgs: dict, grid, angle, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(imgs)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    ext = [grid.u[0] - grid.pixel_u / 2, grid.u[-1] + grid.pixel_u / 2,
           grid.v[0] - grid.pixel_v / 2, grid.v[-1] + grid.pixel_v / 2]
    for ax, (name, img) in zip(axes.flat, imgs.items()):
        m = np.ma.masked_less(img, 0)
        im = ax.imshow(m, extent=ext, origin="upper", cmap="viridis")
        ax.set_title(name)
        ax.set_xlabel("Xb (mm)")
        ax.set_ylabel("Yb (mm)")
        fig.colorbar(im, ax=ax, fraction=0.046, label="WET (mm)")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"Beam {angle.beam_number} G{angle.gantry:.1f} C{angle.collimator:.1f} T{angle.couch:.1f}")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
