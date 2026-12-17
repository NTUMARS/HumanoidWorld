"""Reusable D455 RGB profile and head-fixed G1 camera mounting transform."""
import importlib.util
from pathlib import Path


def load_head_profile(width=640, height=400):
    path = Path(__file__).resolve().parents[3] / 'whole_body_controller/gear_sonic/utils/newton_sim/camera_profile.py'
    spec = importlib.util.spec_from_file_location('delivered_camera_profile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_profile(width=width, height=height)


class HeadMount:
    def __init__(self, labels, *, source_mjcf=False, mjcf_path=None):
        import mujoco
        from scipy.spatial.transform import Rotation
        path = Path(__file__).resolve().parents[3] / 'whole_body_controller/gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_inspire_official_hand.xml'
        model = mujoco.MjModel.from_xml_path(str(mjcf_path or path))
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'head_camera')
        if cid < 0:
            raise ValueError('Source MJCF lacks head_camera')
        self.parent = 'g1/' + model.body(model.cam_bodyid[cid]).name
        body_name = model.body(model.cam_bodyid[cid]).name
        matches = [i for i, label in enumerate(labels) if label == self.parent or
                   (label.startswith('/World/envs/env_0/g1/') and label.rsplit('/', 1)[-1] == body_name)]
        if len(matches) != 1:
            raise ValueError(f'Expected unique head mount parent {self.parent}; got {matches}; labels={labels}')
        self.index = matches[0]
        self.parent = labels[self.index]
        self.position = model.cam_pos[cid].copy()
        self.rotation = Rotation.from_quat(model.cam_quat[cid][[1, 2, 3, 0]])
        self.source = 'delivered MJCF camera; may be occluded by the separate USD head shell'
        if not source_mjcf:
            from .camera_mounts import optical_pose
            # Registered team-CAD D455 head mount (assets/robots/g1/asset.json camera_mounts), colour imager
            # of the official Isaac rsd455.usd. CAD placement on the rev_1_0 torso, not a device calibration.
            self.position, self.rotation = optical_pose('head')
            self.source = 'registered D455 head mount (team CAD) + Isaac rsd455.usd colour imager'

    def pose(self, body_q):
        from scipy.spatial.transform import Rotation
        body = body_q[self.index]
        rotation = Rotation.from_quat(body[3:7])
        position = body[:3] + rotation.apply(self.position)
        xyzw = (rotation * self.rotation).as_quat()
        return position, xyzw  # This locked Isaac Lab version uses xyzw, like Warp.


class ChestMount(HeadMount):
    """Registered D455 chest mount on torso_link; level relative to the torso, not world-stabilized."""

    def __init__(self, labels, *, mjcf_path=None):
        super().__init__(labels, mjcf_path=mjcf_path)
        from .camera_mounts import optical_pose
        # Registered team-CAD D455 chest mount: mounted upside down, image turned upright.
        self.position, self.rotation = optical_pose('chest')
        self.source = 'registered D455 chest mount (team CAD) + Isaac rsd455.usd colour imager'
