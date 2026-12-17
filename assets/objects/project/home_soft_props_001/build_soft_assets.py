"""Author compact deformable surfaces from the retained g1_kitchen source assets.

Run from Humanoid_benchmark with .venv_sim/bin/python. The sibling g1_kitchen
checkout is required only while rebuilding these checked-in derived meshes.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull


REPO = Path(__file__).resolve().parents[4]
SOURCE = REPO.parent / "g1_kitchen"
OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE / "src"))


def source_props():
    from simple_newton.engine.kitchen_bundle_scene import kitchen_xml
    from simple_newton.engine.soft_props import split_soft_geometry
    from simple_newton.runtime.project_catalog import asset_file

    definition = json.loads((SOURCE / "configs/scenes/g1_kitchen_001.json").read_text())
    wanted = {
        "iros_crumpled_paper_000": 1000,
        "iros_paper_cup_000": 600,
        "benchmark_beverage_bottle_023": 800,
        "benchmark_disposable_paper_cup_packaging_bag_000": 1100,
        "iros_beverage_bottle_002": 1000,
        "benchmark_carton_000": 364,
    }
    definition["instances"] = [item for item in definition["instances"] if item["name"] in wanted]
    for item in definition["instances"]:
        item["physics_faces"] = wanted[item["name"]]
    xml = kitchen_xml(asset_file(definition["background_asset"], "physics_mjcf"), definition)
    _, props = split_soft_geometry(xml, definition, "/World/source")
    for item, prop in zip(definition["instances"], props, strict=True):
        # Bake the tested kitchen orientation into the rest mesh. The home
        # instance then uses zero Euler angles and a bottom-plane position.
        points = prop.vertices - prop.origin
        yield prop.key, points, prop.faces, prop.color, {
            "mass_kg": prop.mass_kg,
            "young_pa": prop.young_pa,
            "thickness_m": prop.thickness_m,
            "poisson": prop.poisson,
            "sealed": prop.sealed,
            "source": "g1_kitchen deformable mesh",
            "source_config": item["name"],
        }


def other_props():
    import trimesh

    soft_dir = REPO / "assets/test_platforms/g1_grasp_walk_001/soft_objects"
    for name, mass, color in (
        ("tennis_ball_001", 0.0577, (0.75, 0.82, 0.13, 1.0)),
        ("table_tennis_ball_001", 0.0027, (0.96, 0.95, 0.87, 1.0)),
    ):
        data = np.load(soft_dir / f"{name.removesuffix('_001')}_1000mesh.npz")
        points = data["points_m"][:1000]
        hull = trimesh.Trimesh(points, ConvexHull(points).simplices, process=False)
        hull.fix_normals()
        faces = hull.faces
        yield name, points, faces, color, {
            "mass_kg": mass, "young_pa": 5e7, "thickness_m": .0004 if name.startswith("tennis") else .00035,
            "poisson": .35, "sealed": True, "source": "existing test-platform 1000-vertex surface",
        }
    box = trimesh.load(REPO / "assets/objects/project/square_storage_box_001/square_storage_box_001.obj", force="mesh")
    box.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=5)
    yield "square_storage_box_001", np.asarray(box.vertices), np.asarray(box.faces), (.21, .24, .27, 1.), {
        "mass_kg": .18, "young_pa": 1.5e9, "thickness_m": .002, "poisson": .38,
        "sealed": False, "source": "existing project storage-box mesh",
    }


def lathed_surface(profile, segments=32):
    """Match the existing household silhouettes with one connected shell."""
    import trimesh

    points, rings, faces = [], [], []
    for radius, z in profile:
        if radius == 0.:
            rings.append([len(points)] * segments)
            points.append((0., 0., z))
        else:
            rings.append(list(range(len(points), len(points) + segments)))
            points.extend((radius * math.cos(i * 2 * math.pi / segments),
                           radius * math.sin(i * 2 * math.pi / segments), z)
                          for i in range(segments))
    for row in range(len(rings)):
        next_row = (row + 1) % len(rings)
        for col in range(segments):
            next_col = (col + 1) % segments
            polygon = list(dict.fromkeys((rings[row][col], rings[row][next_col],
                                          rings[next_row][next_col], rings[next_row][col])))
            for i in range(1, len(polygon) - 1):
                faces.append((polygon[0], polygon[i], polygon[i + 1]))
    surface = trimesh.Trimesh(np.asarray(points), np.asarray(faces), process=False)
    surface.fix_normals()
    if not surface.is_watertight or surface.volume <= 0:
        raise ValueError("Household lathed soft shell must be closed and outward-facing")
    return np.asarray(surface.vertices), np.asarray(surface.faces)


def household_props():
    """Reuse the current cup/bottle profiles; only their physics becomes flexible."""
    from humanoid_newton.assets.household_props import CERAMIC_TUMBLER_LINEAR_SCALE

    scale = CERAMIC_TUMBLER_LINEAR_SCALE
    cup_profile = [(radius * scale, z * scale) for radius, z in
                   ((.04, -.055), (.04, .055), (.034, .055),
                    (.034, -.047), (0., -.047), (0., -.055))]
    cup_points, cup_faces = lathed_surface(cup_profile)
    yield "ceramic_tumbler_001", cup_points, cup_faces, (.8, .76, .65, 1.), {
        "mass_kg": .108, "young_pa": 2e9, "thickness_m": .002,
        "poisson": .23, "sealed": False,
        "source": "project-authored household ceramic tumbler profile",
    }
    bottle_profile = ((0., -.12), (.03, -.12), (.034, -.11), (.034, .05),
                      (.017, .09), (.017, .11), (.019, .11), (.019, .12), (0., .12))
    bottle_points, bottle_faces = lathed_surface(bottle_profile)
    yield "water_bottle_001", bottle_points, bottle_faces, (.10, .24, .18, 1.), {
        "mass_kg": .35, "young_pa": 7e8, "thickness_m": .001,
        "poisson": .38, "sealed": True,
        "source": "project-authored household green bottle profile",
    }


def write_asset(name, points, faces, color, physics):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    points = np.asarray(points, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    if not (0 < len(faces) < 2000):
        raise ValueError(f"{name}: triangle budget exceeded: {len(faces)}")
    if np.any(faces < 0) or np.any(faces >= len(points)) or not np.isfinite(points).all():
        raise ValueError(f"{name}: invalid mesh")
    # Store a consistent bottom-centred frame so the scene Z is the support plane.
    points -= np.array([(points[:, 0].min() + points[:, 0].max()) / 2,
                        (points[:, 1].min() + points[:, 1].max()) / 2,
                        points[:, 2].min()])
    folder = OUTPUT / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "surface.npz", vertices_m=points.astype(np.float32), triangles=faces)
    stage = Usd.Stage.CreateNew(str(folder / "visual.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/World/soft_surface")
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, point)) for point in points])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    material = UsdShade.Material.Define(stage, "/World/soft_material")
    shader = UsdShade.Shader.Define(stage, "/World/soft_material/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color[:3])))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.55)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if name == "water_bottle_001":
        # The original bottle has a dark cap. Use a face subset on the same
        # connected soft mesh so the cap cannot detach as a separate object.
        cap_faces = np.flatnonzero(points[faces].mean(axis=1)[:, 2] >= .232)
        subset = UsdGeom.Subset.Define(stage, "/World/soft_surface/cap")
        subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
        subset.CreateIndicesAttr(cap_faces.tolist())
        subset.CreateFamilyNameAttr("materialBind")
        cap_material = UsdShade.Material.Define(stage, "/World/soft_cap_material")
        cap_shader = UsdShade.Shader.Define(stage, "/World/soft_cap_material/surface")
        cap_shader.CreateIdAttr("UsdPreviewSurface")
        cap_shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.035, .035, .04))
        cap_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.55)
        cap_material.CreateSurfaceOutput().ConnectToSource(cap_shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(cap_material)
    stage.GetRootLayer().Save()
    identifier = f"object:project:soft_{name}"
    prefix = f"assets/objects/project/home_soft_props_001/{name}"
    source = physics.pop("source")
    manifest = {
        "id": identifier, "type": "object", "source": source,
        "license_status": ("asset_specific_redistribution_not_verified"
                           if "g1_kitchen" in source else "project_authored"),
        "status": ("low_mesh_deformable_surface_runtime_12_step_smoke_grasp_unverified"
                   if name in {"ceramic_tumbler_001", "water_bottle_001"}
                   else "low_mesh_deformable_surface_runtime_30_step_smoke_grasp_unverified"),
        "files": {"newton_usd": f"{prefix}/visual.usda", "deformable_surface": f"{prefix}/surface.npz"},
        "units": {"length": "metre", "up_axis": "Z", "origin": "center_xy_lowest_z_zero"},
        "physics": {**physics, "particle_count": len(points), "triangle_count": len(faces),
                    "solver": "Newton VBD cloth shell via coupled MJWarp/VBD"},
    }
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(name, len(points), len(faces), flush=True)


def main():
    household_only = "--household-only" in sys.argv[1:]
    if set(sys.argv[1:]) - {"--household-only"}:
        raise SystemExit("Usage: build_soft_assets.py [--household-only]")
    sources = [*household_props()] if household_only else [*source_props(), *other_props(), *household_props()]
    for name, points, faces, color, physics in sources:
        write_asset(name, points, faces, color, physics)
    index_path = REPO / "assets/index.json"
    index = json.loads(index_path.read_text())
    for folder in OUTPUT.iterdir():
        if (folder / "asset.json").is_file():
            data = json.loads((folder / "asset.json").read_text())
            index["assets"][data["id"]] = str((folder / "asset.json").relative_to(REPO / "assets"))
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
