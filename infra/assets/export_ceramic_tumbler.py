"""Export the registered home tumbler as a standalone rigid USD asset."""

import argparse
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdShade

from humanoid_newton.assets.household_props import add_household_props
from humanoid_newton.runtime.project_catalog import REPO_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=(
        REPO_ROOT / 'assets/objects/project/ceramic_tumbler_001/ceramic_tumbler_001.usda'))
    args = parser.parse_args()

    source = Usd.Stage.CreateInMemory()
    add_household_props(source, '/World', {'kitchen'},
                        initial_positions_m={'ceramic_tumbler_001': (0., 0., 0.)},
                        exclude_dynamic_names={'water_bottle_001'})
    output = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(output, 1.)
    UsdGeom.SetStageUpAxis(output, UsdGeom.Tokens.z)

    layer = output.GetRootLayer()
    body_path = Sdf.Path('/CeramicTumbler')
    Sdf.CopySpec(source.GetRootLayer(), '/World/props/ceramic_tumbler_001', layer, body_path)
    body = output.GetPrimAtPath(body_path)
    for name in ('xformOpOrder', 'xformOp:translate', 'xformOp:rotateZ'):
        body.RemoveProperty(name)

    material_path = body_path.AppendChild('ceramic')
    Sdf.CopySpec(source.GetRootLayer(), '/World/materials/prop_ceramic', layer, material_path)
    UsdShade.MaterialBindingAPI(output.GetPrimAtPath(body_path.AppendChild('visual'))).Bind(
        UsdShade.Material.Get(output, material_path))
    output.SetDefaultPrim(body)
    if not layer.Export(str(args.output)):
        raise RuntimeError(f'Could not export {args.output}')


if __name__ == '__main__':
    main()
