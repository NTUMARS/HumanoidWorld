"""Exercise the pedal-to-lid linkage under load and after release."""

from __future__ import annotations

from pathlib import Path
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


ASSET_ROOT = Path(__file__).resolve().parent
PHYSICS = ASSET_ROOT / "physics/garbage_bin.xml"
VISUAL = ASSET_ROOT / "visual/garbage_bin.usda"


def check_closed_visual() -> dict:
    """Check that the viewer's lid zero pose matches the closed lid in the MJCF."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(VISUAL))
    if stage is None:
        raise ValueError(f"Cannot open bin visual: {VISUAL}")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    cover = stage.GetPrimAtPath("/World/garbage_bin/cover/Visual")
    body = stage.GetPrimAtPath("/World/garbage_bin/VisualBlack")
    if not cover or not body:
        raise ValueError("Bin visual is missing the cover or body")
    lid_box = cache.ComputeWorldBound(cover).ComputeAlignedRange()
    body_box = cache.ComputeWorldBound(body).ComputeAlignedRange()
    lid_min, lid_max = lid_box.GetMin(), lid_box.GetMax()
    body_min, body_max = body_box.GetMin(), body_box.GetMax()
    # The lid must sit over the opening and must not overhang the bin by a full lid width front-to-back.
    assert lid_min[1] >= body_min[1] - 0.005, "Lid starts behind the bin at 0 degrees"
    assert lid_max[1] <= body_max[1] + 0.005, "Lid extends past the bin at 0 degrees"
    assert lid_min[2] >= body_max[2] - 0.025, "Lid hangs below the rim at 0 degrees"
    assert lid_max[2] - lid_min[2] < 0.03, "Lid is upright rather than closed at 0 degrees"
    return {"lid_y_m": [float(lid_min[1]), float(lid_max[1])],
            "lid_z_m": [float(lid_min[2]), float(lid_max[2])]}


def check_pedal_floor_clearance() -> dict:
    """Keep the pedal's sole surface and inertial body while clearing a level floor."""
    model = mujoco.MjModel.from_xml_path(str(PHYSICS))
    state = mujoco.MjData(model)
    pedal_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                    "pedal_hinge")
    pedal_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                   "pedal_box")
    pedal_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                                   "pedal_collision_box")
    half_size = model.geom_size[pedal_geom]
    corners = np.array([[x * half_size[0], y * half_size[1], z * half_size[2]]
                        for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])

    def height_bounds() -> tuple[float, float]:
        mujoco.mj_forward(model, state)
        rotation = state.geom_xmat[pedal_geom].reshape(3, 3)
        heights = (corners @ rotation.T)[:, 2] + state.geom_xpos[pedal_geom, 2]
        return float(heights.min()), float(heights.max())

    rest_bottom, rest_top = height_bounds()
    state.qpos[model.jnt_qposadr[pedal_joint]] = model.jnt_range[pedal_joint, 1]
    open_bottom, _ = height_bounds()
    assert abs(rest_top - .0725) < .001, "Pedal sole contact height changed"
    assert open_bottom >= .005, "Pedal proxy intersects the level floor at full travel"
    assert abs(float(model.body_mass[pedal_body]) - .084) < 1e-8
    assert np.allclose(model.body_inertia[pedal_body],
                       [.000288575, .000053375, .0003248], rtol=1e-6)
    return {"rest_bottom_m": rest_bottom, "rest_top_m": rest_top,
            "full_travel_bottom_m": open_bottom}


def check_bottom_support() -> dict:
    """A free probe must settle on the named bin bottom, not the scene floor."""
    root = ET.parse(PHYSICS).getroot()
    for mesh in root.findall('./asset/mesh'):
        mesh.set('file', str((PHYSICS.parent / mesh.get('file')).resolve()))
    world = root.find('worldbody')
    probe = ET.SubElement(world, 'body', name='bottom_support_probe', pos='0 0 0.25')
    ET.SubElement(probe, 'freejoint')
    ET.SubElement(probe, 'geom', name='bottom_support_probe_geom', type='sphere',
                  size='0.015', density='300', contype='1', conaffinity='2')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    bottom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,
                               'garbage_main_bottom_collision_box')
    probe_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                   'bottom_support_probe')
    assert bottom >= 0 and probe_body >= 0
    assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                            int(model.geom_bodyid[bottom])) == 'garbage_main'
    assert np.allclose(model.geom_pos[bottom], [0, 0, 0.01])
    assert np.allclose(model.geom_size[bottom], [0.158, 0.1205, 0.01])

    def drop(x_m: float) -> tuple[float, int]:
        state = mujoco.MjData(model)
        free_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                       'bottom_support_probe')
        state.qpos[model.jnt_qposadr[free_joint]] = x_m
        bottom_contacts = 0
        for _ in range(500):
            mujoco.mj_step(model, state)
            bottom_contacts += sum(contact.geom1 == bottom or contact.geom2 == bottom
                                   for contact in state.contact)
        return float(state.xpos[probe_body, 2]), bottom_contacts

    inside_z, inside_contacts = drop(0.0)
    outside_z, outside_contacts = drop(0.45)
    assert inside_contacts > 100 and 0.03 < inside_z < 0.04
    assert outside_contacts == 0 and outside_z < -1.0
    return {'inside_final_z_m': inside_z, 'inside_bottom_contact_steps': inside_contacts,
            'outside_final_z_m': outside_z, 'outside_bottom_contact_steps': outside_contacts}


def check_mujoco() -> dict:
    model = mujoco.MjModel.from_xml_path(str(PHYSICS))
    state = mujoco.MjData(model)
    pedal_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pedal_box")
    cover_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cover_hinge")
    pedal_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pedal_hinge")
    cover_q = int(model.jnt_qposadr[cover_id])
    pedal_q = int(model.jnt_qposadr[pedal_joint_id])
    peak_lid = 0.0
    assert abs(float(state.qpos[cover_q])) < 1e-8, "Lid is not closed initially"
    for step in range(1600):
        state.qfrc_applied[:] = 0.0
        if step < 600:
            # Apply a downward force to the pedal's collision body, not a lid
            # motor or a direct joint-position override.
            mujoco.mj_applyFT(model, state, np.array([0.0, 0.0, -20.0]),
                              np.zeros(3), state.xpos[pedal_id].copy(), pedal_id,
                              state.qfrc_applied)
        mujoco.mj_step(model, state)
        peak_lid = max(peak_lid, float(np.degrees(state.qpos[cover_q])))
    final_lid = float(np.degrees(state.qpos[cover_q]))
    final_pedal = float(np.degrees(state.qpos[pedal_q]))
    assert peak_lid > 90.0, f"Pedal did not open the lid: {peak_lid:.2f} degrees"
    assert peak_lid < 101.0, f"Lid exceeded its 100-degree limit: {peak_lid:.2f} degrees"
    assert abs(final_lid) < 2.0, f"Lid did not close after release: {final_lid:.2f} degrees"
    return {"peak_lid_deg": peak_lid, "released_lid_deg": final_lid,
            "released_pedal_deg": final_pedal}


def check_newton() -> dict:
    import newton
    from newton.solvers import SolverMuJoCo
    from humanoid_newton.engine.scene_builder import apply_mjcf_inertias

    source = mujoco.MjModel.from_xml_path(str(PHYSICS))
    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)
    builder.add_mjcf(str(PHYSICS), parse_visuals=False,
                     collapse_fixed_joints=False, skip_equality_constraints=False,
                     ctrl_direct=True)
    apply_mjcf_inertias(builder, source,
                        [name.rsplit("/", 1)[-1] for name in builder.body_label])
    model = builder.finalize(device="cpu")
    solver = SolverMuJoCo(model, use_mujoco_cpu=True)
    current, next_state, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, current.joint_q, current.joint_qd, current)
    body_names = [name.rsplit("/", 1)[-1] for name in model.body_label]
    joint_names = [name.rsplit("/", 1)[-1] for name in model.joint_label]
    shape_names = [name.rsplit('/', 1)[-1] for name in model.shape_label]
    bottom_shape = shape_names.index('garbage_main_bottom_collision_box')
    assert int(model.shape_body.numpy()[bottom_shape]) == body_names.index('garbage_main')
    base_id = body_names.index("garbage_main")
    pedal_id = body_names.index("pedal_box")
    cover_id = joint_names.index("cover_hinge")
    cover_q = int(model.joint_q_start.numpy()[cover_id])
    base_pose = current.body_q.numpy()[base_id].copy()
    peak_lid = 0.0
    assert abs(float(current.joint_q.numpy()[cover_q])) < 1e-8, "Newton lid is not closed initially"
    for step in range(1600):
        current.clear_forces()
        forces = np.zeros((model.body_count, 6), dtype=np.float32)
        if step < 600:
            forces[pedal_id, 2] = -20.0
        current.body_f.assign(forces)
        solver.step(current, next_state, control, None, 0.002)
        current, next_state = next_state, current
        peak_lid = max(peak_lid, float(np.degrees(current.joint_q.numpy()[cover_q])))
    final_lid = float(np.degrees(current.joint_q.numpy()[cover_q]))
    base_delta = float(np.linalg.norm(current.body_q.numpy()[base_id] - base_pose))
    assert peak_lid > 80.0, f"Newton pedal did not open the lid: {peak_lid:.2f} degrees"
    assert peak_lid < 101.0, f"Newton lid exceeded its 100-degree limit: {peak_lid:.2f} degrees"
    assert abs(final_lid) < 5.0, f"Newton lid did not close: {final_lid:.2f} degrees"
    assert base_delta < 1e-6, f"Fixed bin base moved: {base_delta:.6f}"
    return {"peak_lid_deg": peak_lid, "released_lid_deg": final_lid,
            "base_delta": base_delta}


if __name__ == "__main__":
    print(json.dumps({"closed_visual": check_closed_visual(),
                      "pedal_floor_clearance": check_pedal_floor_clearance(),
                      "bottom_support": check_bottom_support(),
                      "mujoco": check_mujoco(), "newton_cpu": check_newton()},
                     indent=2, ensure_ascii=False))
