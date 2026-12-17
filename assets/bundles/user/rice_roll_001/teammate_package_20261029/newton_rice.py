"""Newton 1.6 volumetric wrapped rice roll; SI metres, kg, seconds.

The rice and tightly contacting wrapper form one effective viscoelastic solid.
The visual wrapper is skinned to that solid; individual film sheets are not
independently simulated. Material values are tunable modeling assumptions.
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import os
import tempfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "asset" / "newton"
CACHE = Path(os.environ.get("RICE_RUNTIME", str(Path(tempfile.gettempdir()) / "newton_rice_roll")))
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("WARP_CACHE_PATH", str(CACHE / "warp_cache"))
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
os.environ.setdefault("OVRTX_SKIP_USD_CHECK", "1")
os.environ["TEMP"] = str(CACHE)
os.environ["TMP"] = str(CACHE)
tempfile.tempdir = str(CACHE)

import numpy as np
import warp as wp
import newton


DEFAULTS = {
    "young_modulus_pa": 120000.0,
    "poisson_ratio": 0.40,
    "damping_pa_s": 120.0,
    "density": 750.0,
    "friction": 0.5,
    "particle_radius_m": 0.0005,
    "contact_stiffness": 50000.0,
    "contact_damping": 60.0,
    "contact_detection_gap_m": 0.002,
    # Newton's 0.01 m/s default smooths low-speed friction too broadly for a
    # 70 mm object.  1e-5 preserves the Coulomb near-static response and avoids
    # accumulated tangential creep without freezing positions or velocities.
    "friction_velocity_epsilon_m_s": 1.0e-5,
}


def load_physics(params=None):
    cfg = dict(DEFAULTS)
    path = DATA / "physics.json"
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8-sig")))
    if params:
        cfg.update(params)
    if "density_kg_m3" in cfg:
        cfg["density"] = cfg["density_kg_m3"]
    return cfg


def horizontal_rotation():
    """Local Z -> world X, local Y -> -world Z, local X -> -world Y."""
    return wp.quat(-0.5, 0.5, -0.5, 0.5)


def add_rice_roll(builder, *, position=(0.0, 0.0, 0.0), rotation=None, params=None):
    """Append the tetrahedral rice roll and return its particle/tet intervals.

    Call builder.color() after adding all scene soft bodies. Use SolverVBD and
    full-surface rigid/soft contacts, as in RiceScene below. Rigid mesh obstacles
    require an SDF for those full-surface contacts.
    """
    cfg = load_physics(params)
    data = np.load(DATA / "volume.npz")
    vertices = np.asarray(data["vertices"], dtype=np.float32)
    tets = np.asarray(data["tets"], dtype=np.int32)
    E, nu = float(cfg["young_modulus_pa"]), float(cfg["poisson_ratio"])
    if not (E > 0 and -1 < nu < 0.5):
        raise ValueError("Require E > 0 and -1 < Poisson ratio < 0.5")
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    begin = builder.particle_count
    tet_begin = len(builder.tet_indices)
    rotation = wp.quat_identity() if rotation is None else rotation
    builder.add_soft_mesh(
        pos=wp.vec3(*position), rot=rotation, scale=1.0, vel=wp.vec3(),
        vertices=vertices.tolist(), indices=tets.ravel().tolist(),
        density=float(cfg["density"]), k_mu=mu, k_lambda=lam,
        k_damp=float(cfg["damping_pa_s"]),
        particle_radius=float(cfg["particle_radius_m"]),
        add_surface_mesh_edges=True, tri_ke=0.0, tri_ka=0.0,
        edge_ke=0.0, edge_kd=0.0, validate_mesh=True,
        label="WrappedRiceRoll_" + "x".join(f"{value * 1000:g}" for value in cfg.get("dimensions_m_L_W_T", (.12, .07, .07))) + "mm",
    )
    return {
        "particle_start": begin, "particle_end": builder.particle_count,
        "tet_start": tet_begin, "tet_end": len(builder.tet_indices),
        "vertices": vertices, "tets": tets,
        "surface_faces": np.asarray(data["surface_faces"], dtype=np.int32),
        "params": cfg, "position": tuple(position), "rotation": rotation,
        "lame_mu_pa": mu, "lame_lambda_pa": lam,
    }


@wp.func
def _smooth(u: float):
    v = wp.clamp(u, 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


@wp.func
def _pad_height(t: float, mode: int, press_height: float):
    z = float(0.16)
    if mode == 1:
        if t < 1.0:
            z = 0.16
        elif t < 2.5:
            z = 0.16 - (0.16 - press_height) * _smooth((t - 1.0) / 1.5)
        elif t < 3.2:
            z = press_height
        elif t < 4.0:
            z = press_height + (0.16 - press_height) * _smooth((t - 3.2) / 0.8)
        else:
            z = 0.16
    return z


@wp.kernel
def _command_pad(
    time: wp.array(dtype=float), mode: wp.array(dtype=int), offset: float, dt: float,
    pad: int, press_height: float, q0: wp.array(dtype=wp.transform), q1: wp.array(dtype=wp.transform),
    v0: wp.array(dtype=wp.spatial_vector), v1: wp.array(dtype=wp.spatial_vector),
):
    t = time[0] + offset
    z0 = _pad_height(t, mode[0], press_height)
    z1 = _pad_height(t + dt, mode[0], press_height)
    velocity = wp.spatial_vector(wp.vec3(0.0, 0.0, (z1 - z0) / dt), wp.vec3())
    q0[pad] = wp.transform(wp.vec3(0.0, 0.0, z0), wp.quat_identity())
    q1[pad] = wp.transform(wp.vec3(0.0, 0.0, z1), wp.quat_identity())
    v0[pad] = velocity
    v1[pad] = velocity


@wp.kernel
def _tick(time: wp.array(dtype=float), dt: float):
    time[0] = time[0] + dt


class RiceScene:
    """Drop or top-pad compression demo, driven by genuine Newton contact forces."""
    frame_dt = 1.0 / 60.0

    def __init__(self, *, device="cuda:0", mode="drop", substeps=8, iterations=16,
                 params=None, use_graph=True):
        if mode not in ("drop", "press"):
            raise ValueError("mode must be drop or press")
        self.device = str(wp.get_device(device))
        self.mode = mode
        self.substeps = int(substeps)
        if self.substeps < 1 or self.substeps % 2:
            raise ValueError("Use an even positive number of substeps")
        self.dt = self.frame_dt / self.substeps
        self.iterations = int(iterations)
        self.t = 0.0
        self.frame = 0
        self.graph = None
        self.settings = load_physics(params)
        length, width, thickness = self.settings.get("dimensions_m_L_W_T", (.12, .07, .07))
        # Preserve the demonstrated compression ratio as asset size changes.
        self.pad_press_height = .005 + thickness * (.050 / .070)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0, 0, -9.81))
        self.rice = add_rice_roll(
            builder, position=(-length * .5, 0.0, thickness * .5 + .015), rotation=horizontal_rotation(),
            params=self.settings,
        )
        cfg = builder.default_shape_cfg.copy()
        cfg.mu = float(self.settings["friction"])
        cfg.ke = float(self.settings["contact_stiffness"])
        cfg.kd = float(self.settings["contact_damping"])
        builder.add_ground_plane(cfg=cfg)
        self.pad_body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.16), wp.quat_identity()),
            is_kinematic=True, mass=1.0, label="KinematicCompressionPad",
        )
        builder.add_shape_box(
            self.pad_body, hx=0.075, hy=0.060, hz=0.005, cfg=cfg,
            color=(0.14, 0.24, 0.34), label="CompressionPad",
        )
        builder.color()
        self.model = builder.finalize(device=self.device)
        self.model.soft_contact_ke = float(self.settings["contact_stiffness"])
        self.model.soft_contact_kd = float(self.settings["contact_damping"])
        self.model.soft_contact_mu = float(self.settings["friction"])
        self.solver = newton.solvers.SolverVBD(
            self.model, iterations=self.iterations,
            friction_epsilon=float(self.settings["friction_velocity_epsilon_m_s"]),
            integrate_with_external_rigid_solver=True,
            particle_enable_self_contact=False,
            rigid_body_particle_contact_buffer_size=4096,
        )
        self.a, self.b = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(
            self.model, enable_rigid_soft_full_surface_contact=True,
            soft_contact_gap=float(self.settings["contact_detection_gap_m"]),
            soft_contact_max=max(65536, self.model.particle_count * 32),
        )
        self.contacts = self.pipeline.contacts()
        self.clock = wp.zeros(1, dtype=float, device=self.device)
        self.mode_gpu = wp.array([1 if mode == "press" else 0], dtype=int, device=self.device)
        self.rest = self.model.particle_q.numpy().copy()
        self.tets = self.model.tet_indices.numpy().astype(np.int32)
        D = np.stack([self.rest[self.tets[:, i]] - self.rest[self.tets[:, 0]] for i in (1, 2, 3)], axis=2)
        self.rest_det = np.linalg.det(D)
        if not np.all(self.rest_det > 0):
            raise ValueError("Rest tetrahedral mesh has inverted or degenerate elements")
        self.rest_inv = np.linalg.inv(D)
        self.mass_kg = float(self.model.particle_mass.numpy().sum())
        self._advance()  # Allocate collision/VBD scratch buffers before capture.
        self.reset()
        if use_graph and wp.get_device(self.device).is_cuda:
            with wp.ScopedCapture(device=self.device) as capture:
                self._advance()
            self.graph = capture.graph
            self.reset()

    def _advance(self):
        for substep in range(self.substeps):
            self.a.clear_forces()
            wp.launch(
                _command_pad, 1,
                inputs=[self.clock, self.mode_gpu, substep * self.dt, self.dt,
                        self.pad_body, self.pad_press_height, self.a.body_q, self.b.body_q,
                        self.a.body_qd, self.b.body_qd], device=self.device,
            )
            self.pipeline.collide(self.a, self.contacts)
            self.solver.step(self.a, self.b, self.control, self.contacts, self.dt)
            self.a, self.b = self.b, self.a
        wp.launch(_tick, 1, inputs=[self.clock, self.frame_dt], device=self.device)

    def step(self, frames=1):
        for _ in range(int(frames)):
            if self.graph is not None:
                wp.capture_launch(self.graph)
            else:
                self._advance()
            self.frame += 1
            self.t = self.frame * self.frame_dt

    def reset(self):
        self.solver.reset(self.a)
        self.solver.reset(self.b)
        for state in (self.a, self.b):
            wp.copy(state.particle_q, self.model.particle_q)
            state.particle_qd.zero_()
            wp.copy(state.body_q, self.model.body_q)
            state.body_qd.zero_()
            state.clear_forces()
        self.clock.zero_()
        self.mode_gpu.assign(np.array([1 if self.mode == "press" else 0], dtype=np.int32))
        self.pipeline.reset_contact_matching()
        self.t = 0.0
        self.frame = 0

    def start_press(self):
        """Start a pad cycle from the current solved soft-body state."""
        self.mode = "press"
        self.mode_gpu.assign(np.array([1], dtype=np.int32))
        self.clock.zero_()
        self.t = 0.0
        self.frame = 0
        # Retract only the kinematic pad, including when restarting mid-cycle.
        # Keep particle positions, velocities and solver history intact so a
        # settled or hand-deformed rice roll does not jump back to its drop pose.
        wp.launch(
            _command_pad, 1,
            inputs=[self.clock, self.mode_gpu, 0.0, self.dt,
                    self.pad_body, self.pad_press_height, self.a.body_q, self.b.body_q,
                    self.a.body_qd, self.b.body_qd], device=self.device,
        )

    def start_drop(self):
        self.mode = "drop"
        self.reset()

    def current_phase(self):
        if self.mode == "drop":
            return "Drop / settle"
        if self.t < 1.0:
            return "Settle"
        if self.t < 2.5:
            return "Compress"
        if self.t < 3.2:
            return "Hold"
        if self.t < 4.0:
            return "Release"
        return "Recover / settle"

    def metrics(self):
        q = self.a.particle_q.numpy()
        qd = self.a.particle_qd.numpy()
        D = np.stack([q[self.tets[:, i]] - q[self.tets[:, 0]] for i in (1, 2, 3)], axis=2)
        J = np.linalg.det(D) / self.rest_det
        bounds = np.array([q.min(axis=0), q.max(axis=0)])
        pad_z = float(self.a.body_q.numpy()[self.pad_body, 2])
        return {
            "time_s": self.t, "phase": self.current_phase(),
            "finite": bool(np.isfinite(q).all() and np.isfinite(qd).all()),
            "min_z_m": float(bounds[0, 2]),
            "floor_penetration_m": float(max(0.0, float(self.settings["particle_radius_m"]) - bounds[0, 2])),
            "extents_xyz_m": (bounds[1] - bounds[0]).tolist(),
            "height_m": float(bounds[1, 2] - bounds[0, 2]),
            "tet_J_min": float(J.min()), "tet_J_p01": float(np.quantile(J, .01)),
            "tet_J_max": float(J.max()), "inverted_tets": int((J <= 0).sum()),
            "max_speed_m_s": float(np.linalg.norm(qd, axis=1).max()),
            "rms_speed_m_s": float(np.sqrt(np.mean(np.sum(qd * qd, axis=1)))),
            "pad_bottom_m": pad_z - .005,
            "soft_contacts": int(self.contacts.soft_contact_count.numpy()[0]),
        }
