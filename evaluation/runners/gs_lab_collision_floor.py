"""Author the registered LAB collision floor and run isolated native drop probes.

The full Gaussian import is copied without modification. Physics and rendering
use separate AssetBinding URIs. No robot controller or hand routines are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import newton
import numpy as np
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from humanoid_newton.engine.scene_builder import AssetBinding, AssetSceneBuilder
from humanoid_newton.runtime.project_catalog import asset_file, asset_metadata


ASSET_ID = "scene:project:lab_home_001"
ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def author_asset(background: Path, metadata: dict) -> dict:
    paths = {key: ROOT / relative for key, relative in metadata["files"].items()}
    visual = paths["visual_usd"]
    visual.parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha256(background)
    if visual.exists():
        if sha256(visual) != source_hash:
            raise ValueError("Existing LAB background differs; refusing to replace it")
    else:
        shutil.copy2(background, visual)
    source = Usd.Stage.Open(str(visual))
    fields = [p for p in source.Traverse() if p.GetTypeName() == "ParticleField3DGaussianSplat"]
    if len(fields) != 1:
        raise ValueError("Expected one original Gaussian field")
    if UsdGeom.GetStageUpAxis(source) != UsdGeom.Tokens.z:
        raise ValueError("LAB collision configuration requires source Z-up")
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(fields[0])
    if not np.array_equal(np.asarray(matrix), np.eye(4)):
        raise ValueError("LAB collision configuration requires identity source transform")

    cfg = metadata["collision_floor"]
    xmin, ymin, xmax, ymax = cfg["bounds_xy_source_units"]
    top, thickness = cfg["top_z_source_units"], cfg["thickness_source_units"]
    if not (xmin < xmax and ymin < ymax and thickness > 0):
        raise ValueError("Invalid registered floor bounds")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/lab_home_001")
    stage.SetDefaultPrim(root.GetPrim())
    floor = UsdGeom.Cube.Define(stage, "/lab_home_001/floor_collision")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d((xmin+xmax)/2, (ymin+ymax)/2, top-thickness/2))
    floor.AddScaleOp().Set(Gf.Vec3d(xmax-xmin, ymax-ymin, thickness))
    floor.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    floor.CreatePurposeAttr(UsdGeom.Tokens.proxy)
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim()).CreateCollisionEnabledAttr(True)
    # Resolver attributes in the installed Newton 1.5.1 schema.
    floor.GetPrim().CreateAttribute("newton:contactGap", Sdf.ValueTypeNames.Float).Set(cfg["contact_gap"])
    floor.GetPrim().CreateAttribute("newton:contactMargin", Sdf.ValueTypeNames.Float).Set(cfg["contact_margin"])
    material = UsdShade.Material.Define(stage, "/lab_home_001/floor_physics_material")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(cfg["friction"])
    physics.CreateDynamicFrictionAttr(cfg["friction"])
    physics.CreateRestitutionAttr(cfg["restitution"])
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Export(str(paths["collision_usd"]))

    # A file-backed stage resolves the relative references at authoring time.
    combined = Usd.Stage.Open(str(paths["usd"])) if paths["usd"].exists() else Usd.Stage.CreateNew(str(paths["usd"]))
    UsdGeom.SetStageUpAxis(combined, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(combined, 1.0)
    root = UsdGeom.Xform.Define(combined, "/lab_home_001")
    combined.SetDefaultPrim(root.GetPrim())
    for name, key in (("background", "visual_usd"), ("physics", "collision_usd")):
        child = UsdGeom.Xform.Define(combined, f"/lab_home_001/{name}")
        child.GetPrim().GetReferences().AddReference(os.path.relpath(paths[key], paths["usd"].parent))
    combined.GetRootLayer().Save()
    return {"source_sha256": source_hash, "visual_sha256": sha256(visual),
            "gaussian_count": len(fields[0].GetAttribute("positions").Get()),
            "visual_file_byte_identical": source_hash == sha256(visual)}


class Manager:
    def create_builder(self):
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.default_shape_cfg.gap = 0.0
        builder.default_shape_cfg.margin = 0.0
        return builder


def probe_floor(metadata: dict, output: Path, device: str) -> dict:
    cfg = metadata["collision_floor"]
    visual_stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(visual_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(visual_stage, 1.0)
    scene = AssetSceneBuilder(Manager(), visual_stage, load_visual_shapes=False)
    scene.builder.begin_world()
    scene.add(AssetBinding(ASSET_ID, "usd", str(asset_file(ASSET_ID, "collision_usd")),
                           str(asset_file(ASSET_ID, "visual_usd")), "/World/lab_home_001", "lab_home_001"))
    imported = scene.counts()
    if imported != {"bodies": 0, "joints": 0, "shapes": 1}:
        raise ValueError(f"Unexpected floor import: {imported}")
    flags = int(scene.builder.shape_flags[0])
    if flags & int(newton.ShapeFlags.VISIBLE) or not flags & int(newton.ShapeFlags.COLLIDE_SHAPES):
        raise ValueError("Floor must collide without rendering")
    pose = np.asarray(scene.builder.shape_transform[0])
    half = np.asarray(scene.builder.shape_scale[0])
    actual_top = float(pose[2] + half[2])
    if abs(actual_top - cfg["top_z_source_units"]) > 1e-6:
        raise ValueError("Imported collision surface differs from registered height")
    # The production visual stage contains the original field, no collision cube.
    if any(p.HasAPI(UsdPhysics.CollisionAPI) for p in scene.stage.Traverse()):
        raise ValueError("Collider leaked into the production visual stage")
    scene.stage.GetRootLayer().Export(str(output / "asset_binding_visual.usda"))

    xmin, ymin, xmax, ymax = cfg["bounds_xy_source_units"]
    radius, drop_height, dt, steps = 0.05, 0.4, 0.005, 600
    xy = [(float(x), float(y)) for x in np.linspace(xmin+0.5, xmax-0.5, 3)
          for y in np.linspace(ymin+0.5, ymax-0.5, 3)]
    # Outside control verifies the finite collider is not a hidden global plane.
    xy.append((xmax+1.0, ymax+1.0))
    bodies = []
    for index, (x, y) in enumerate(xy):
        body = scene.builder.add_body(xform=wp.transform((x, y, actual_top+radius+drop_height), wp.quat_identity()),
                                      label=f"drop_probe_{index}")
        scene.builder.add_shape_sphere(body, radius=radius,
                                       cfg=newton.ModelBuilder.ShapeConfig(density=1000, mu=cfg["friction"],
                                                                          restitution=0, gap=0, margin=0),
                                       label=f"drop_probe_{index}_sphere")
        bodies.append(body)
    scene.builder.end_world()
    with wp.ScopedDevice(device):
        model = scene.builder.finalize()
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=(device == "cpu"),
                                            use_mujoco_contacts=True, integrator="implicitfast",
                                            nconmax=512, njmax=512)
        current, next_state, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, current.joint_q, current.joint_qd, current)
        samples = []
        for step in range(steps):
            current.clear_forces()
            solver.step(current, next_state, control, None, dt)
            current, next_state = next_state, current
            if step >= steps-100:
                samples.append(current.body_q.numpy()[bodies, :3])
        positions, velocity = current.body_q.numpy()[bodies, :3], current.body_qd.numpy()[bodies, 3:6]
    bottom_error = positions[:-1, 2] - radius - actual_top
    settling_span = np.ptp(np.asarray(samples)[:, :-1, 2], axis=0)
    speed = np.linalg.norm(velocity[:-1], axis=1)
    passed = bool(np.isfinite(positions).all() and np.max(np.abs(bottom_error)) < 0.002
                  and np.max(settling_span) < 0.0001 and np.max(speed) < 0.01
                  and positions[-1, 2] < actual_top-1)
    result = {"passed": passed, "device": device, "solver": "Newton SolverMuJoCo",
              "newton_version": newton.__version__, "steps": steps, "dt_s": dt,
              "import_counts": imported, "floor_shape_flags": flags,
              "floor_is_visible": False, "visual_stage_has_colliders": False,
              "top_z_source_units": actual_top, "half_extents_source_units": half.tolist(),
              "source_units_metric_calibration": "Provisional; not independently surveyed",
              "probe_count_on_floor": len(xy)-1, "final_positions_source_units": positions.tolist(),
              "bottom_error_source_units": bottom_error.tolist(),
              "max_abs_bottom_error_source_units": float(np.max(np.abs(bottom_error))),
              "max_final_speed_source_units_per_s": float(np.max(speed)),
              "max_settling_z_span_source_units": float(np.max(settling_span)),
              "outside_control_fell_below_floor": bool(positions[-1, 2] < actual_top-1),
              "limitations": "Floor-only rigid drop probes; no G1 standing, walking, wall or furniture contact validation"}
    (output / "collision_validation.json").write_text(json.dumps(result, indent=2)+"\n")
    if not passed:
        raise RuntimeError("Native floor contact probe failed; see collision_validation.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", required=True, type=Path, help="Unmodified full LAB Gaussian import")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = asset_metadata(ASSET_ID)
    build = author_asset(args.background.resolve(), metadata)
    (args.output / "asset_build.json").write_text(json.dumps(build, indent=2)+"\n")
    result = probe_floor(metadata, args.output, args.device)
    print(json.dumps({**build, "contact_passed": result["passed"],
                      "max_bottom_error_source_units": result["max_abs_bottom_error_source_units"]}), flush=True)


if __name__ == "__main__":
    main()
