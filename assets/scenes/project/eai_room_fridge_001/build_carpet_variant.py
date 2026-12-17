"""Build the eai room scan's carpet-corrected visual variant (asset field ``visual_carpet_v1_usd``), an opt-in background
for tasks whose robot views are aligned with the real D455 videos (task b4 first; b6 and the others keep ``visual_usd``).

Why (2026-11-13, owner: changes that make the simulation look like the real room go into the assets, not only into a
task's camera look): against the real first frames of the b4 pillow demos the scan's carpet reads too bright in both robot
views, after each view's camera look (evaluation/runners/task_data/b4/20261111_real_vs_sim/look_fit_v3):
- head view: luminance 70-77 against the real 54-61; the look cannot darken it without bending the bedspread's navy,
  which sits at the same level in the scan's baked light;
- chest view, the floor under the desk: 14-23 against the real 5-12.
Corrections that differed between the two views (the bedspread's navy: lifted in the head view, matching as it is in the
chest view) are the cameras' and stay in the task's camera look (docs/robot_view_colour_alignment.md).

What: the source scan's splats lying on the floor (within BAND_M of a floor height map: per 25 cm cell the densest 2 cm
layer of opaque splats near its bottom, median-filtered) that are carpet-coloured (luminance below Y_MAX, saturation below SAT_MAX)
get their colour (0.5 + C0 SH, degree 0) times CARPET_SCALE. Positions, shapes, opacities and every other splat are
unchanged; the file keeps the source's prim layout, so it is a drop-in background.

    PYTHONPATH=src PXR_WORK_THREAD_LIMIT=1 .venv_sim/bin/python assets/scenes/project/eai_room_fridge_001/build_carpet_variant.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, Vt

REPO = Path(__file__).resolve().parents[4]
BUNDLE = REPO/'assets/bundles/user/eai_room_fridge_001'
SOURCE = BUNDLE/'room_without_fridge_cabinets_glass_doors_lower_or_side_doors_sofa_north50.usdc'  # visual_usd
OUTPUT = BUNDLE/'room_without_fridge_cabinets_glass_doors_lower_or_side_doors_sofa_north50_carpet_v1.usdc'
SH_C0 = 0.28209479177387814
CELL_M, BAND_M = .25, .025
Y_MAX, SAT_MAX = .5, .3
CARPET_SCALE = .6  # linear colour factor; head view: 72 -> about 58 under b4's look, which is then refitted


def floor_heights(pos, opacity):
    """Per splat, the floor height under it: in its 25 cm cell, the densest 2 cm layer of opaque splats within 25 cm
    above the cell's 1st height percentile (the floor surface; sparse floaters below it and furniture above it do not
    move it; a 3rd-percentile estimate sat 6 cm under the surface, on the floaters). Cells with fewer than 30 opaque
    splats take the room's median; median-filtered 5x5."""
    from scipy.ndimage import median_filter
    x0, y0 = pos[:, 0].min(), pos[:, 1].min()
    ix, iy = ((pos[:, 0] - x0)/CELL_M).astype(int), ((pos[:, 1] - y0)/CELL_M).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    heights = np.full((nx, ny), np.nan)
    opaque = opacity > .3
    cell = (ix*ny + iy)[opaque]
    order = np.argsort(cell, kind='stable')
    cells, z = cell[order], pos[opaque, 2][order]
    starts = np.r_[0, np.flatnonzero(np.diff(cells)) + 1, len(cells)]
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a >= 30:
            zz = z[a:b]
            low = np.percentile(zz, 1)
            zz = zz[zz < low + .25]
            counts, edges = np.histogram(zz, bins=np.arange(low, low + .25 + .02, .02))
            k = int(counts.argmax())
            heights[cells[a]//ny, cells[a] % ny] = float(np.median(zz[(zz >= edges[k]) & (zz < edges[k + 1])]))
    median = float(np.nanmedian(heights))
    heights = median_filter(np.where(np.isnan(heights), median, heights), 5)
    return heights[ix, iy], median


def main():
    stage = Usd.Stage.Open(str(SOURCE))
    field = stage.GetPrimAtPath('/GaussianScene/Splats')
    pos = np.asarray(field.GetAttribute('positions').Get(), float)
    opacity = np.asarray(field.GetAttribute('opacities').Get(), float)
    sh = np.asarray(field.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get(), float)
    if field.GetAttribute('radiance:sphericalHarmonicsDegree').Get() != 0 or sh.shape != pos.shape:
        raise ValueError('expected degree-0 SH, one colour per splat')
    rgb = .5 + SH_C0*sh
    lum = rgb @ np.array([.299, .587, .114])
    sat = (rgb.max(1) - rgb.min(1))/np.maximum(rgb.max(1), 1e-6)
    floor, median = floor_heights(pos, opacity)
    carpet = (np.abs(pos[:, 2] - floor) < BAND_M) & (opacity > .1) & (lum < Y_MAX) & (sat < SAT_MAX)
    new = sh.copy()
    new[carpet] = (rgb[carpet]*CARPET_SCALE - .5)/SH_C0
    layer = Sdf.Layer.FindOrOpen(str(SOURCE))
    out = Sdf.Layer.CreateNew(str(OUTPUT))
    out.TransferContent(layer)
    out_stage = Usd.Stage.Open(out)
    out_stage.GetPrimAtPath('/GaussianScene/Splats').GetAttribute('radiance:sphericalHarmonicsCoefficients').Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(new, np.float32)))
    out.customLayerData = dict(out.customLayerData, carpet_variant=dict(
        source=SOURCE.name, builder='assets/scenes/project/eai_room_fridge_001/build_carpet_variant.py',
        carpet_scale=CARPET_SCALE, band_m=BAND_M, y_max=Y_MAX, sat_max=SAT_MAX, carpet_splats=int(carpet.sum()),
        floor_median_z=round(median, 3)))
    out.Save()
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    print(json.dumps(dict(output=str(OUTPUT.relative_to(REPO)), splats=len(pos), carpet_splats=int(carpet.sum()),
                          carpet_luminance_before=np.percentile(lum[carpet], [10, 50, 90]).round(3).tolist(),
                          floor_median_z=round(median, 3), bytes=OUTPUT.stat().st_size, sha256=digest), indent=1))


if __name__ == '__main__':
    main()
