"""Build the registered rigid mug object:project:gso_mug_white_001 from the Google Scanned Objects photo scan Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White
(a tall white porcelain mug with an all-over bead relief; CC BY 4.0, Google LLC).

Run explicitly with the simulator Python (.venv_sim/bin/python assets/objects/project/gso_mug_white_001/build_usd.py); runtime loads
the resulting USD and never imports this converter. The original GSO archive stays unchanged in source/ (provenance in
source/provenance.json). The shared converter is infra/assets/build_gso_mug.py: levelled on the foot, origin at the
centre of the body's bottom, +Z the mug axis; scanned mesh and texture as the visual; convex hulls of the body and the
handle as the colliders.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ASSET_DIR = Path(__file__).resolve().parent
ROOT = ASSET_DIR.parents[3]
sys.path.insert(0, str(ROOT/'infra/assets'))
from build_gso_mug import build  # noqa: E402

ASSET_ID = 'object:project:gso_mug_white_001'
GSO_NAME = 'Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White'
ARCHIVE = ASSET_DIR/'source'/f'{GSO_NAME}.zip'
# Estimate, not weighed: a typical glazed stoneware/porcelain mug of this size.
MASS_KG = .32
FRICTION = .5  # glazed ceramic on lacquered wood, estimate
ROUGHNESS = .3  # glossy glaze
TEXTURE_PX = 2048  # the scan's 4096 px texture resized; the mug spans ~200 px in the robot cameras
COLOUR_GAIN_RGB = (1., 1., 1.)  # the scan's colours unchanged


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(build(asset_id=ASSET_ID, asset_dir=ASSET_DIR, archive=ARCHIVE, gso_name=GSO_NAME, prim='MugWhite',
                           mass_kg=MASS_KG, friction=FRICTION, roughness=ROUGHNESS, texture_size=TEXTURE_PX,
                           colour_gain=COLOUR_GAIN_RGB, output_name='gso_mug_white.usdc'), indent=2))
