"""Render-only A7 door appearance; preserves physics and baseline white."""
from pathlib import Path
import json, os

def apply(stage, directory):
    from pxr import UsdShade, Sdf, Gf, UsdGeom
    variant = os.environ.get("A7_DOOR_APPEARANCE", "normal")
    if variant not in ("normal", "gray", "wood"):
        raise ValueError("Unsupported A7 door appearance: " + variant)
    targets = []
    if variant != "normal":
        mat = UsdShade.Material.Define(stage, "/World/ReviewDoorMaterial")
        shader = UsdShade.Shader.Define(stage, "/World/ReviewDoorMaterial/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.6)
        if variant == "wood":
            texture = Path(os.environ.get("A7_WOOD_TEXTURE", Path(__file__).resolve().parents[3] / "assets/objects/project/eai_b3_desk_75cm_001/textures/desk_wood_scan_matched.png"))
            if not texture.is_file():
                raise FileNotFoundError(texture)
            uv = UsdShade.Shader.Define(stage, "/World/ReviewDoorMaterial/st")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tex = UsdShade.Shader.Define(stage, "/World/ReviewDoorMaterial/tex")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        else:
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.32, .32, .32))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        for prim in stage.Traverse():
            path = str(prim.GetPath()).lower()
            if "lower_cabinets_left_3" in path and "right_door" in path and prim.IsA(UsdGeom.Gprim):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
                targets.append(str(prim.GetPath()))
        if not targets:
            raise RuntimeError("A7 target door material geometry not found")
    (Path(directory) / "door_appearance.json").write_text(json.dumps({"variant":variant,"targets":targets}, indent=2))
    return variant != "normal"
