"""Portable USD loader for the scanned rigid hamper. Uses Newton 1.6 CPU MuJoCo."""
from runtime_setup import configure
configure()
from pathlib import Path
import numpy as np
import newton, warp as wp, mujoco

ROOT=Path(__file__).resolve().parent

def create_simulation():
    builder=newton.ModelBuilder(up_axis=newton.Axis.Z,gravity=(0,0,-9.81))
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    result=builder.add_usd(str(ROOT/'BeigeHamper.usd'),floating=True,
                          enable_self_collisions=False,xform=wp.transform(wp.vec3(0,0,.1),wp.quat_identity()))
    cfg=builder.default_shape_cfg.copy()
    cfg.mu=.5;cfg.margin=0.;cfg.gap=0.;cfg.ke=62500.;cfg.kd=500.;cfg.density=0.;cfg.restitution=0.
    builder.add_ground_plane(cfg=cfg,label='Ground')
    ball=builder.add_body(xform=wp.transform(wp.vec3(0,0,.95),wp.quat_identity()),mass=.05,label='Test_ball')
    builder.add_shape_sphere(ball,radius=.035,cfg=cfg,color=(.25,.55,.9),label='Test_ball')
    builder.body_inertia[ball]=wp.mat33(np.eye(3,dtype=np.float32)*(.4*.05*.035**2))
    model=builder.finalize(device='cpu')
    solver=newton.solvers.SolverMuJoCo(model,use_mujoco_cpu=True,iterations=100,cone='elliptic',
        nconmax=4096,njmax=16384,enable_multiccd=True,update_data_interval=0)
    # Necessary for this installed Newton 1.6 / MuJoCo 3.12 compound-body asset.
    # Checked with actual free-fall and container-opening tests in validation.json.
    solver.mj_model.opt.disableflags|=mujoco.mjtDisableBit.mjDSBL_MIDPHASE
    return model,solver,model.state(),model.state(),model.control()
