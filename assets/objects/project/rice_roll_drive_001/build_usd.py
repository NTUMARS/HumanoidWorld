"""Convert the original Drive rice-roll visual once; physics stays in its native tetrahedral mesh.

Run explicitly with ``.venv_sim/bin/python assets/objects/project/rice_roll_drive_001/build_usd.py``.
This preserves the package's mesh, normals, UVs, scale and texture files. It generates no robot or room.
UsdPreviewSurface shares one normal between its base and coat lobes; the source's separate coat normal
is retained in the immutable package but cannot be represented separately by this portable material.

Material semantics: https://openusd.org/22.08/spec_usdpreviewsurface.html
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


ASSET_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASSET_DIR.parents[3]
BUNDLE_ROOT = REPO_ROOT / "assets/bundles/user/rice_roll_001"
PACKAGE_ROOT = BUNDLE_ROOT / "teammate_package_20261029"
OUTPUT = ASSET_DIR / "visual/rice_roll_visual.usdc"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_files() -> dict[str, Path]:
    """Check the source identities recorded when the unchanged Drive archive was imported."""
    provenance = json.loads((BUNDLE_ROOT / "provenance.json").read_text())
    names = ["asset/manifest.json", "asset/newton/visual.json", "asset/newton/visual.npz",
             "asset/newton/volume.npz"]
    names += ["asset/textures/" + name + ".png"
              for name in ("basecolor", "normal", "roughness", "coat_normal", "coat_roughness")]
    files = {name: PACKAGE_ROOT / name for name in names}
    for name, path in files.items():
        record = provenance["files"][name]
        if path.is_symlink() or not path.is_file() or path.stat().st_size != record["size_bytes"]:
            raise ValueError(f"Missing or modified original visual input: {name}")
        if digest(path) != record["sha256"]:
            raise ValueError(f"Original visual input failed SHA-256 verification: {name}")
    return files


def uv_texture(stage, material_path, name, path, output_directory, reader, *, color=False, normal=False):
    texture = UsdShade.Shader.Define(stage, material_path.AppendChild(name))
    texture.CreateIdAttr("UsdUVTexture")
    relative = Path(os.path.relpath(path, output_directory)).as_posix()
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(relative))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if color else "raw")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    if normal:
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2., 2., 2., 1.))
        texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1., -1., -1., 0.))
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    texture.CreateOutput("r", Sdf.ValueTypeNames.Float)
    return texture


def create_material(stage, source, files, output_directory):
    material = UsdShade.Material.Define(stage, "/RiceRoll/material")
    surface = UsdShade.Shader.Define(stage, "/RiceRoll/material/surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    values = source["newton_material"]
    for name, value in (("metallic", values["metallic"]), ("ior", values["base_ior"]),
                        ("clearcoat", values["coat_weight"]), ("opacity", 1.)):
        surface.CreateInput(name, Sdf.ValueTypeNames.Float).Set(float(value))
    reader = UsdShade.Shader.Define(stage, "/RiceRoll/material/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for key, channel, input_name, kind, color, normal in (
        ("basecolor", "rgb", "diffuseColor", Sdf.ValueTypeNames.Color3f, True, False),
        ("normal", "rgb", "normal", Sdf.ValueTypeNames.Normal3f, False, True),
        ("roughness", "r", "roughness", Sdf.ValueTypeNames.Float, False, False),
        ("coat_roughness", "r", "clearcoatRoughness", Sdf.ValueTypeNames.Float, False, False),
    ):
        texture = uv_texture(stage, material.GetPath(), key + "_texture",
                             files["asset/textures/" + key + ".png"], output_directory, reader,
                             color=color, normal=normal)
        surface.CreateInput(input_name, kind).ConnectToSource(texture.ConnectableAPI(), channel)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    material.GetPrim().SetCustomDataByKey(
        "sourceCoatNormal", Path(os.path.relpath(files["asset/textures/coat_normal.png"], output_directory)).as_posix())
    material.GetPrim().SetCustomDataByKey(
        "conversionLimit", "UsdPreviewSurface uses the base normal for both lobes; separate source coat normal is retained but not applied.")
    return material


def build(output: Path = OUTPUT) -> dict:
    files = source_files()
    source = json.loads(files["asset/manifest.json"].read_text(encoding="utf-8-sig"))
    with np.load(files["asset/newton/visual.npz"], allow_pickle=False) as data:
        points = np.asarray(data["vertices"], dtype=np.float32)
        normals = np.asarray(data["normals"], dtype=np.float32)
        uvs = np.asarray(data["uvs"], dtype=np.float32)
        faces = np.asarray(data["faces"], dtype=np.int32)
        bind_indices = np.asarray(data["bind_indices"], dtype=np.int32)
        bind_weights = np.asarray(data["bind_weights"], dtype=np.float32)
    with np.load(files["asset/newton/volume.npz"], allow_pickle=False) as data:
        particles = np.asarray(data["vertices"], dtype=np.float32)
    if (points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape
            or uvs.shape != (len(points), 2) or faces.ndim != 2 or faces.shape[1] != 3
            or not np.isfinite(points).all() or not np.isfinite(normals).all()
            or not np.isfinite(uvs).all() or faces.min() < 0 or faces.max() >= len(points)
            or bind_indices.shape != (len(points), 4) or bind_weights.shape != bind_indices.shape
            or bind_indices.min() < 0 or bind_indices.max() >= len(particles)):
        raise ValueError("Invalid original visual mesh or tetrahedral skin binding")
    # Some original bindings extrapolate outside their tet. Preserve them; do not clamp their weights.
    skinned = (particles[bind_indices] * bind_weights[..., None]).sum(axis=1)
    rest_error = float(np.linalg.norm(skinned - points, axis=1).max())
    if rest_error > 1e-6 or not np.allclose(bind_weights.sum(axis=1), 1., atol=1e-6):
        raise ValueError("Original tetrahedral binding does not reproduce the visual rest shape")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, "/RiceRoll")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("source", "Wrapped rice roll; original dimensions and UV mesh.")
    mesh = UsdGeom.Mesh.Define(stage, "/RiceRoll/mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack((points.min(0), points.max(0)))))
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(uvs))
    material = create_material(stage, source, files, output.parent)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(output))
    restored = UsdGeom.Mesh(reopened.GetPrimAtPath("/RiceRoll/mesh"))
    for actual, expected in ((restored.GetPointsAttr().Get(), points),
                             (restored.GetNormalsAttr().Get(), normals),
                             (UsdGeom.PrimvarsAPI(restored).GetPrimvar("st").Get(), uvs),
                             (restored.GetFaceVertexIndicesAttr().Get(), faces.ravel())):
        if not np.array_equal(np.asarray(actual), expected):
            raise ValueError("USD round-trip changed source mesh data")
    report = dict(
        output=str(output.relative_to(REPO_ROOT)) if output.is_relative_to(REPO_ROOT) else str(output),
        sha256=digest(output), size_bytes=output.stat().st_size, mesh_prim="/RiceRoll/mesh",
        vertices=len(points), triangles=len(faces), bounds_m=[points.min(0).tolist(), points.max(0).tolist()],
        size_xyz_m=(points.max(0)-points.min(0)).tolist(), skin_rest_error_max_m=rest_error,
        geometry_modified=False, uv_flipped=False, physics_authored=False,
        normal_convention="OpenGL tangent-space +Y; raw texture decoded to [-1,1]",
        material="UsdPreviewSurface base normal/roughness and clearcoat/clearcoat roughness",
        material_limit="Independent original coat normal is retained in source metadata but not applied by UsdPreviewSurface.",
        original_texture_count=5, used_texture_count=4,
        sources={str(path.relative_to(REPO_ROOT)): dict(sha256=digest(path), size_bytes=path.stat().st_size)
                 for path in files.values()},
    )
    (ASSET_DIR / "build_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    print(json.dumps(build(parser.parse_args().output), indent=2))
