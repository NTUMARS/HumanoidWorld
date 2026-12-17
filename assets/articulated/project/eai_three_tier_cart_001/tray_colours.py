"""Give the trolley's reconstructed tray and frame meshes the real cart's colour (every object
colour must match the real videos; he saw the top tier's grid in another colour than the two lower tiers).

The package reconstructs the top tier as a wire grid mesh (/Trolley/Frame/RestoredGrid, diffuse 0.055/0.059/0.051,
metallic 0.15, roughness 0.72: about 67 sRGB, the real cart's 68-72 of darken_scan.py) but the two lower tiers as
solid 'repair' floors and walls and the frame bevels/seats/side frames as pure black (0, 0, 0, roughness 0.6), which
render darker than the real's shelves (head view: real lower shelves median 99, frame post 72). This writes overrides
into the display sublayer cart_dark_colours.usdc so every tray/frame mesh takes the top grid's material values.
Display only; physics and the package are unchanged. Verify with a render (evaluation/runners/task_data/b6 review render).

    PYTHONPATH=src .venv_sim/bin/python assets/articulated/project/eai_three_tier_cart_001/tray_colours.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAYER = HERE/'cart_dark_colours.usdc'
# diffuse 0.11 (the package's top grid 0.055; 0.16 read 111 / 53, too grey): with the grid material on every tray and frame mesh the head view read
# trays 57 / posts 23 sRGB against the real 99 / 72 (ep0 frame 250, 2026-11-06); the real matte black cart is a dark grey
# under the lab lights. The top grid material (RestoredGrid) takes the same values.
GRID = dict(diffuseColor=(.11, .113, .106), metallic=.15, roughness=.72)
GROUPS = ('BottomRepair', 'MiddleRepair', 'GridSeat', 'SideFrames')


def main():
    from pxr import Gf, Sdf, Usd, UsdShade
    stage = Usd.Stage.Open(str(HERE/'eai_three_tier_cart_001.usda'))
    layer = Sdf.Layer.FindOrOpen(str(LAYER))
    stage.SetEditTarget(Usd.EditTarget(layer))
    done = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'Material' or not any(prim.GetName().startswith(g) or f'_{g}_' in prim.GetName()
                                                        for g in GROUPS):
            continue
        for shader in prim.GetChildren():
            api = UsdShade.Shader(shader)
            if not api:
                continue
            for name, value in GRID.items():
                inp = api.GetInput(name)
                if not inp:
                    continue
                inp.Set(Gf.Vec3f(*value) if isinstance(value, tuple) else float(value))
            done.append(prim.GetName())
    # The material constants alone do not take: these materials carry an (unconnected) UsdUVTexture of the scan's
    # baked tray colour and OVRTX rendered the lower trays light grey whatever the constant (b6 check renders
    # 2026-11-06: hiding the Repair meshes removed the white trays; the top grid's texture-free RestoredGrid material
    # renders the real's dark grey). So every tray/frame mesh is bound to RestoredGrid itself.
    grid = stage.GetPrimAtPath('/Trolley/Materials/RestoredGrid')
    surface = UsdShade.Shader(stage.GetPrimAtPath('/Trolley/Materials/RestoredGrid/Surface'))
    for name, value in GRID.items():
        surface.GetInput(name).Set(Gf.Vec3f(*value) if isinstance(value, tuple) else float(value))
    rebound = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if prim.GetTypeName() == 'Mesh' and any(f'/Frame/{g}' in path for g in GROUPS):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(grid))
            rebound.append(path.split('/Frame/')[1])
    layer.Save()
    report = dict(layer=LAYER.name, materials=sorted(set(done)), rebound_to_RestoredGrid=rebound, values=GRID,
                  evidence='top grid material of the package (67 sRGB) against the real cart 68-72 sRGB (darken_scan.py)')
    (HERE/'tray_colours_report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
