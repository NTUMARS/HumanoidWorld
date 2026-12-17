"""Darken the trolley's scanned splats to the real cart's blackness (the real cart is black; the
scan's trays carry baked-in reflections and render light grey).

Measured on the head-camera frames: the real cart's pixels in ep18 frame 230 of wb-trash-bin-sonic-v11-first30 have a
median sRGB luminance of 68-72 (dark pixels, frame and trays) where the scan's frame splats have a median of 112 and
the trays 134-158 (sRGB of the SH degree-0 colour). A uniform factor FACTOR on the linear colour of every Frame splat
(0.30: median 112 -> 63, trays -> 88-96; shading and wear keep their relative contrast) is written as an override layer
(cart_dark_colours.usdc, a sublayer of eai_three_tier_cart_001.usda) over the package's /Trolley/Frame/Scan. The casters
and wheels keep the package's reconstructed black finish. The package itself is unchanged.

    PYTHONPATH=src .venv_sim/bin/python assets/articulated/project/eai_three_tier_cart_001/darken_scan.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[2]/'bundles/user/eai_three_tier_cart_001/Trolley_Newton_SolidTrays_v3_8/Trolley.usdc'
OUTPUT = HERE/'cart_dark_colours.usdc'
FACTOR = .30
SH0 = .28209479  # degree-0 spherical harmonic: colour = 0.5 + SH0 * coefficient


def srgb(c):
    return np.where(c <= .0031308, 12.92*c, 1.055*np.power(np.clip(c, 0, 1), 1/2.4) - .055)


def main():
    from pxr import Sdf, Usd, Vt, Gf
    source = Usd.Stage.Open(str(PACKAGE))
    scan = source.GetPrimAtPath('/Trolley/Frame/Scan')
    sh = np.asarray(scan.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get(), np.float32)
    linear = np.clip(.5 + SH0*sh, 0., 1.)
    dark = linear*FACTOR
    new_sh = ((dark - .5)/SH0).astype(np.float32)
    layer = Sdf.Layer.CreateNew(str(OUTPUT))
    stage = Usd.Stage.Open(layer)
    prim = stage.OverridePrim('/Trolley/Frame/Scan')
    attr = prim.CreateAttribute('radiance:sphericalHarmonicsCoefficients', Sdf.ValueTypeNames.Float3Array)
    attr.Set(Vt.Vec3fArray.FromNumpy(new_sh))
    layer.customLayerData = {'source': str(PACKAGE.relative_to(HERE.parents[2])), 'factor': FACTOR,
                             'basis': 'real ep18 head frame 230: cart median sRGB 68-72; scan frame splats 112, trays 134-158'}
    layer.Save()
    before, after = (srgb(linear).mean(1)*255, srgb(dark).mean(1)*255)
    report = dict(output=OUTPUT.name, splats=int(len(sh)), factor=FACTOR,
                  srgb_luminance_before={k: round(float(np.percentile(before, q)), 1) for k, q in (('p10', 10), ('p50', 50), ('p90', 90))},
                  srgb_luminance_after={k: round(float(np.percentile(after, q)), 1) for k, q in (('p10', 10), ('p50', 50), ('p90', 90))},
                  real_reference='wb-trash-bin-sonic-v11-first30 ep18 ego_view frame 230: cart pixels median 68-72 sRGB')
    (HERE/'darken_scan_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
