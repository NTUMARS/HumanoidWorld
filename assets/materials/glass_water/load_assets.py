"""Import the two free rigid containers. Live liquid: runtime/viewer.py."""
import os
# USD 26.3 on the tested Windows build needs this before USD initialization.
os.environ.setdefault('PXR_WORK_THREAD_LIMIT','1')
from pathlib import Path
import newton
import warp as wp

ROOT=Path(__file__).resolve().parent

def create_builder():
    builder=newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    for folder,x in [('glass_bottle_water',-.14),('glass_cup',.1)]:
        builder.add_usd(str(ROOT/folder/'Newton.usda'),floating=True,
            xform=wp.transform(wp.vec3(x,0.,.002),wp.quat_identity()))
    return builder

if __name__=='__main__':
    model=create_builder().finalize(device='cpu')
    print('Loaded rigid bodies:',model.body_count,'shapes:',model.shape_count)
    print('Live fluid demo: python runtime/viewer.py --demo')
