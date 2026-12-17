#!/usr/bin/env python3
"""Drive the floor washer interactively in the regular Newton window."""

from __future__ import annotations

import argparse
from pathlib import Path

import newton
import warp as wp


ASSET_DIR = Path(__file__).resolve().parent
MJCF_PATH = ASSET_DIR / "physics" / "floor_washer_i6_001.xml"
FRAME_DT = 1.0 / 60.0
SUBSTEPS = 4
SUBSTEP_DT = FRAME_DT / SUBSTEPS
PUSH_FORCE_N = 50.0


@wp.kernel
def apply_handle_wrench(
    body_q: wp.array[wp.transform],
    body_f: wp.array[wp.spatial_vector],
    joint_f: wp.array[float],
    base_id: int,
    handle_id: int,
    steering_dof: int,
    drive: float,
    steer: float,
):
    """Apply push/pull force along the handle direction; steering input is disabled in this preview."""
    handle_rotation = wp.transform_get_rotation(body_q[handle_id])
    # +Y is the washer's forward direction. Only the horizontal component is used so pushing cannot tip it over.
    forward = wp.quat_rotate(handle_rotation, wp.vec3(0.0, 1.0, 0.0))
    forward = wp.vec3(forward[0], forward[1], 0.0)
    if wp.length(forward) > 1.0e-5:
        forward = wp.normalize(forward)
    force = forward * drive
    body_f[base_id] = body_f[base_id] + wp.spatial_vector(force, wp.vec3(0.0, 0.0, 0.0))
    joint_f[steering_dof] = steer


def build_scene(device: str):
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    builder.default_shape_cfg.ke = 1.0e5
    builder.default_shape_cfg.kd = 1.0e3
    builder.default_shape_cfg.kf = 1.0e3
    builder.default_shape_cfg.mu = 0.8
    builder.add_ground_plane(color=(0.25, 0.27, 0.29))
    builder.add_mjcf(
        str(MJCF_PATH),
        floating=True,
        parse_visuals=True,
        parse_visuals_as_colliders=False,
        no_class_as_colliders=True,
        enable_self_collisions=False,
        collapse_fixed_joints=False,
    )
    model = builder.finalize(device=device)
    return model


def find_body(model: newton.Model, name: str) -> int:
    labels = getattr(model, "body_label", None)
    if labels is not None:
        for index, label in enumerate(labels):
            if str(label) == name or str(label).endswith(f"/{name}"):
                return index
    names = getattr(model, "body_name", None)
    if names is not None:
        for index, label in enumerate(names):
            if str(label) == name:
                return index
    raise RuntimeError(f"Body not found in the Newton model: {name}")


def find_joint_dof(model: newton.Model, name: str) -> int:
    for index, label in enumerate(model.joint_label):
        if str(label).endswith(f"/{name}"):
            return int(model.joint_qd_start.numpy()[index])
    raise RuntimeError(f"Joint not found in the Newton model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Newton preview of the floor washer")
    parser.add_argument("--device", default=None, help="Warp device, e.g. cuda:0 or cpu")
    parser.add_argument("--push-force", type=float, default=PUSH_FORCE_N, help="push/pull force in N")
    args = parser.parse_args()

    wp.init()
    device = args.device or ("cuda:0" if wp.is_cuda_available() else "cpu")
    model = build_scene(device)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    solver = newton.solvers.SolverMuJoCo(model, njmax=512, nconmax=256, cone="elliptic")
    main_body = find_body(model, "main_body")
    floorhead = find_body(model, "floorhead")
    steering_dof = find_joint_dof(model, "steering_yaw")

    print("Floor washer loaded in Newton.")
    print("Up: push the handle forward  Down: pull it back (steering input hidden)")
    print("W/A/S/D, Q/E, mouse and wheel control the Newton camera; Space pauses/resumes.")
    print(f"Current input: push/pull {args.push_force:.1f} N.")

    viewer = newton.viewer.ViewerGL(width=1440, height=900, vsync=True, paused=False)
    viewer.set_model(model)
    viewer.set_camera(pos=wp.vec3(-0.80, -1.05, 0.72), pitch=-20.0, yaw=38.0)

    def draw_controls(imgui):
        imgui.text("Floor washer: Up push / Down pull")
        imgui.text("W / A / S / D, Q / E and mouse control the Newton camera")
        imgui.text("Space pauses or resumes; right-drag picks objects")

    viewer.register_ui_callback(draw_controls, position="panel")

    simulation_time = 0.0
    while viewer.is_running():
        viewer.begin_frame(simulation_time)
        if viewer.should_step():
            drive = (float(viewer.is_key_down("up")) - float(viewer.is_key_down("down"))) * args.push_force
            for _ in range(SUBSTEPS):
                state_0.clear_forces()
                # Newton mouse picking still works; its force adds to the keyboard force.
                viewer.apply_forces(state_0)
                wp.launch(
                    apply_handle_wrench,
                    dim=1,
                    inputs=[state_0.body_q, state_0.body_f, control.joint_f,
                            floorhead, main_body, steering_dof, drive, 0.0],
                    device=model.device,
                )
                solver.step(state_0, state_1, control, None, SUBSTEP_DT)
                state_0, state_1 = state_1, state_0
                simulation_time += SUBSTEP_DT
        viewer.log_state(state_0)
        viewer.end_frame()

    solver.destroy()
    viewer.close()


if __name__ == "__main__":
    main()
