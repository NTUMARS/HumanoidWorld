"""Build lower_cabinets_side_1_counter.usda: the eai three-drawer cabinet (lower_cabinets_side_1, A29's) with its own
countertop, for rooms without the eai counter run (B17 E). The countertop's material is A29's black marble counter
(the Stone material of MarbleCountertops in a29_marble_countertops_overlay_v1.usdc, whose 'Return' slab is this counter
run: top 0.8174 m). In the eai room the counter over the side run is part of the
scanned room (Gaussian splats, collision from side_cabinets_authoring.counter_slab of configs/scenes/eai_room_fridge_001.json);
elsewhere the cabinet alone shows its bare top board. This copies the cabinet's USD (same bodies, joints, materials and
drawer-front textures, referenced from its folder) and adds one solid black slab to the cabinet body, sized as that
counter_slab over this cabinet: top at world 0.8174 m with the cabinet origin at z 0.035 (local 0.7824), 0.0324 m thick
(down to the top board's upper face, local 0.75), from the wall (local x -0.603) to 1.2 cm past the drawer fronts,
the cabinet's 0.5 m width.

    python assets/articulated/project/lower_cabinets_side_1_counter/build_usd.py
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'lower_cabinets_side_1'/'lower_cabinets_side_1.usda'
TARGET = HERE/'lower_cabinets_side_1_counter.usda'
NAME = 'lower_cabinets_side_1_counter'
X0, X1, Z0, Z1, HALF_Y = -0.603, 0.012, 0.75, 0.7824, 0.25

COUNTER = f'''
        def Cube "countertop" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
        )
        {{
            rel material:binding = </{NAME}/materials/countertop>
            double size = 1
            float3 xformOp:scale = ({X1 - X0:.4f}, {2*HALF_Y:.4f}, {Z1 - Z0:.4f})
            double3 xformOp:translate = ({(X0 + X1)/2:.4f}, 0, {(Z0 + Z1)/2:.4f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }}
'''
MATERIAL = f'''        def Material "countertop"
        {{
            token outputs:surface.connect = </{NAME}/materials/countertop/surface.outputs:surface>

            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.012, 0.012, 0.012)
                float inputs:roughness = 0.43
                float inputs:metallic = 0
                float inputs:ior = 1.5
                token outputs:surface
            }}
        }}

'''


def main():
    text = SOURCE.read_text(encoding='utf-8').replace('lower_cabinets_side_1', NAME)
    text = text.replace(f'@{NAME}_', '@../lower_cabinets_side_1/lower_cabinets_side_1_')  # the textures stay there
    marker = '        def Material "counter_underside"'
    assert text.count(marker) == 1
    text = text.replace(marker, MATERIAL + marker)
    top = text.index('        def Cube "top" (')
    end = text.index('\n        }\n', top) + len('\n        }\n')
    text = text[:end] + COUNTER + text[end:]
    TARGET.write_text(text, encoding='utf-8', newline='\n')
    print('wrote', TARGET)


if __name__ == '__main__':
    main()
