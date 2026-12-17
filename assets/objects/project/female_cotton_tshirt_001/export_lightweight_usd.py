"""Export the baked cotton T-shirt as a portable, textured OpenUSD mesh."""

import argparse
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


ROOT = Path(__file__).resolve().parent


def export(output: Path, mesh_path: Path, texture_path: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(mesh_path) as mesh:
        points = mesh["vertices"]
        faces = mesh["indices"]
        panel_uvs_mm = mesh["panel_verts"] * 1000.0
        visual_uvs = mesh["visual_uvs"]

    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Style3D_Female_T_Shirt")
    stage.SetDefaultPrim(root.GetPrim())

    shirt = UsdGeom.Mesh.Define(stage, "/Style3D_Female_T_Shirt/Cloth")
    shirt.CreatePointsAttr([Gf.Vec3f(*map(float, point)) for point in points])
    shirt.CreateFaceVertexCountsAttr([3] * len(faces))
    shirt.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
    shirt.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    shirt.CreateDoubleSidedAttr(True)
    primvars = UsdGeom.PrimvarsAPI(shirt.GetPrim())
    pattern = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pattern.Set([Gf.Vec2f(*map(float, uv)) for uv in panel_uvs_mm])
    cotton_uv = primvars.CreatePrimvar("cotton_st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    cotton_uv.Set([Gf.Vec2f(*map(float, uv)) for uv in visual_uvs])
    shirt.GetPrim().CreateAttribute("userProperties:arealDensityKgM2", Sdf.ValueTypeNames.Float, custom=True).Set(0.177)

    material = UsdShade.Material.Define(stage, "/Style3D_Female_T_Shirt/Cotton")
    surface = UsdShade.Shader.Define(stage, "/Style3D_Female_T_Shirt/Cotton/PreviewSurface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.875, 0.839, 0.769))

    st_reader = UsdShade.Shader.Define(stage, "/Style3D_Female_T_Shirt/Cotton/UV")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("cotton_st")
    st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, "/Style3D_Female_T_Shirt/Cotton/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    relative_texture = os.path.relpath(texture_path, output.parent).replace("\\", "/")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(relative_texture))
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.GetInput("diffuseColor").ConnectToSource(texture.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(shirt.GetPrim())
    UsdShade.MaterialBindingAPI(shirt.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    # Keep OpenUSD's final blank line out of the published text asset so the
    # repository whitespace check accepts a freshly rebuilt file.
    output.write_bytes(output.read_bytes().rstrip(b"\r\n") + b"\n")
    print(f"Exported {output} ({len(points)} vertices, {len(faces)} faces)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "Female_T_Shirt_light.usda")
    parser.add_argument("--mesh", type=Path, default=ROOT / "Female_T_Shirt_light.clothmesh")
    parser.add_argument("--texture", type=Path, default=ROOT / "cotton_weave.png")
    options = parser.parse_args()
    export(options.output.resolve(), options.mesh.resolve(), options.texture.resolve())
