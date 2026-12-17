"""Snapshot-only OpenGL cameras with a separate USD visual model.

No solver is created for the visual model. Source layers and physical models
are never edited. ViewerGL matrix overrides are isolated to this adapter.
"""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


def visual_stage_overlay(source):
    """Preserve stage-level coordinates without writing to source layers."""
    from pxr import Sdf, Usd, UsdGeom
    layer = Sdf.Layer.CreateAnonymous('snapshot_visual.usda')
    layer.subLayerPaths = [source.GetRootLayer().identifier]
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    return stage


def is_disabled_visual_body(stage, label):
    """Only explicitly disabled rigid bodies may remain at their authored pose."""
    from pxr import UsdPhysics
    prim = stage.GetPrimAtPath(label)
    return bool(prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)
                and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False)


class USDVisualCapture:
    def __init__(self, sim, task):
        import newton
        from pxr import UsdPhysics
        from .head_camera import load_head_profile

        self.physics = sim.physics_manager
        labels = list(self.physics.get_model().body_label)
        # An anonymous overlay keeps all external USD references/material assets.
        self.stage = visual_stage_overlay(sim.stage)
        for prim in list(self.stage.Traverse()):
            if prim.IsA(UsdPhysics.Joint):
                prim.SetActive(False)
        for label in labels:
            prim = self.stage.GetPrimAtPath(label)
            if not prim:
                raise ValueError(f'Missing visual body prim: {label}')
            UsdPhysics.RigidBodyAPI.Apply(prim)
        builder = newton.ModelBuilder(up_axis='Z')
        builder.add_usd(self.stage, load_visual_shapes=True, load_static_visual_shapes=True,
                        hide_collision_shapes=False, skip_mesh_approximation=True,
                        load_sites=False, parse_mujoco_options=False)
        lookup = {label: i for i, label in enumerate(labels)}
        # Kitchen background contains authored rigid-body schemas on fixed lamps
        # and the range hood. They are visual-only in this project's scene.
        static_prefix = '/World/envs/env_0/room/background/'
        missing = [label for label in builder.body_label
                   if label not in lookup and not label.startswith(static_prefix)
                   and not is_disabled_visual_body(self.stage, label)]
        if missing:
            raise ValueError(f'Unmapped USD visual bodies: {missing}')
        self.visual_indices = [i for i, label in enumerate(builder.body_label) if label in lookup]
        self.indices = [lookup[label] for label in builder.body_label if label in lookup]
        self.model = builder.finalize(device='cuda:0')
        self.state = self.model.state()
        self.poses = self.state.body_q.numpy().copy()
        self.profile = load_head_profile(width=task['cameras']['width'], height=task['cameras']['height'])

    def sync(self):
        self.poses[self.visual_indices] = self.physics.get_state_0().body_q.numpy()[self.indices]
        self.state.body_q.assign(self.poses)


class OpenGLCapture(USDVisualCapture):
    def __init__(self, sim, task):
        import warp as wp
        from newton.viewer import ViewerGL
        super().__init__(sim, task)
        self.viewer = ViewerGL(width=task['cameras']['width'], height=task['cameras']['height'],
                               headless=True, vsync=False)
        self.viewer.set_model(self.model)
        self.frame = wp.empty((self.profile['height'], self.profile['width'], 3), dtype=wp.uint8,
                              device='cuda:0')
        self.viewer.show_ui = False

    def close(self):
        self.viewer.close()

    def render(self, camera):
        self.sync()
        rotation = Rotation.from_quat(camera.rotation).as_matrix()
        view = np.eye(4)
        view[:3, :3] = rotation.T
        view[:3, 3] = -rotation.T @ camera.position
        p = self.profile
        fx, fy, cx, cy = p['fx'], p['fy'], p['cx'], p['cy']
        w, h = p['width'], p['height']
        if not camera.calibrated:
            fx = fy = w * 24. / 36.
            cx, cy = w / 2., h / 2.
        near, far = .01, 100.
        projection = np.array([[2*fx/w, 0, 1-2*cx/w, 0],
                               [0, 2*fy/h, 2*cy/h-1, 0],
                               [0, 0, -(far+near)/(far-near), -2*far*near/(far-near)],
                               [0, 0, -1, 0]], dtype=np.float32)
        self.viewer.camera.pos = camera.position
        self.viewer.camera.get_view_matrix = lambda scaling=1.: view.T.astype(np.float32).ravel()
        self.viewer.camera.get_projection_matrix = lambda: projection.T.ravel()
        self.viewer.begin_frame(0.)
        self.viewer.log_state(self.state)
        self.viewer.end_frame()
        return self.viewer.get_frame(self.frame)


class OpenGLCamera:
    def __init__(self, renderer, *, calibrated=True):
        self._renderer = renderer
        self.calibrated = calibrated
        self.position = np.zeros(3)
        self.rotation = np.array([0., 0., 0., 1.])
        self.data = SimpleNamespace(output={})

    def set_world_poses(self, positions, orientations, *, convention):
        if convention != 'opengl':
            raise ValueError('OpenGL camera requires xyzw OpenGL poses')
        self.position = np.asarray(positions[0])
        self.rotation = np.asarray(orientations[0])

    def set_world_poses_from_view(self, eyes, targets):
        self.position = np.asarray(eyes[0])
        back = self.position - np.asarray(targets[0])
        back /= np.linalg.norm(back)
        right = np.cross([0., 0., 1.], back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        self.rotation = Rotation.from_matrix(np.column_stack([right, up, back])).as_quat()

    def update(self, dt, *, force_recompute):
        frame = self._renderer.render(self)
        self.data.output['rgb'] = SimpleNamespace(warp=frame.reshape((1, *frame.shape)))
