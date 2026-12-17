"""Strict single-camera frame boundary around native IsaacLab renderers."""
from dataclasses import dataclass
import math


def validate_resolution(width, height):
    if any(not isinstance(v, int) or v <= 0 or v % 2 for v in (width, height)):
        raise ValueError('Video width and height must be positive even integers')


def require_profile_memory(profile, total_mib, *, local_probe=False):
    """Return formal hardware eligibility; allow explicitly requested local measurements."""
    if profile not in ('newton_warp', 'ovrtx', 'isaac_rtx'):
        raise ValueError(f'Unknown renderer: {profile}')
    eligible = profile != 'isaac_rtx' or total_mib >= 16384
    if not eligible and not local_probe:
        raise ValueError(f'Isaac RTX formal N4 gate requires >= 16384 MiB; found {total_mib} MiB')
    return eligible


@dataclass(frozen=True)
class RenderFrame:
    camera_id: str
    rgb: object
    step_id: int
    timestamp_s: float

    @classmethod
    def from_native(cls, camera_id, output, step_id, timestamp_s, *, width, height):
        import numpy as np
        raw = np.asarray(output)
        if raw.dtype != np.uint8 or raw.shape not in ((1, height, width, 3), (1, height, width, 4)):
            raise ValueError(f'Invalid native RGB output: {raw.shape}, {raw.dtype}')
        if not camera_id or type(step_id) is not int or step_id < 0 or not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError('Invalid render frame identity or time')
        rgb = raw[0, :, :, :3].copy()
        rgb.flags.writeable = False
        return cls(camera_id, rgb, step_id, timestamp_s)


class FrameSequence:
    """Episode frames only. Warmup rendering never calls append."""
    def __init__(self, camera_id, physics_dt, ticks_per_frame):
        self.camera_id, self.physics_dt = camera_id, physics_dt
        self.ticks_per_frame, self.frames = ticks_per_frame, []

    def append(self, frame):
        if frame.camera_id != self.camera_id or not math.isclose(
                frame.timestamp_s, frame.step_id * self.physics_dt, abs_tol=1e-9):
            raise ValueError('Frame camera or timestamp differs from physics')
        if self.frames and frame.step_id != self.frames[-1].step_id + self.ticks_per_frame:
            raise ValueError('Stale or skipped physics step in episode frames')
        self.frames.append(frame)


def validate_bindings(body_paths, joint_paths, visual_paths, camera_path, parent_body):
    """Reject missing USD counterparts before the first camera render."""
    bodies, joints, paths = set(body_paths), set(joint_paths), set(visual_paths)
    missing = (bodies | joints | {camera_path}) - paths
    if missing:
        raise ValueError(f'Missing render binding: {sorted(missing)}')
    if not bodies or not joints or parent_body not in bodies or not camera_path.startswith(parent_body + '/'):
        raise ValueError('Camera mount or articulated visual bindings are incomplete')
    return {'bodies': len(bodies), 'joints': len(joints), 'camera': camera_path, 'parent': parent_body}


def validate_reset_images(initial, before_reset, after_reset):
    """Require visible motion, then a return toward the initial image in those pixels."""
    import numpy as np
    images = [np.asarray(frame) for frame in (initial, before_reset, after_reset)]
    if any(frame.dtype != np.uint8 or frame.shape != images[0].shape for frame in images):
        raise ValueError('Reset images must have identical uint8 RGB shapes')
    if images[0].ndim != 3 or images[0].shape[-1] != 3:
        raise ValueError('Reset images must be RGB')
    first, before, after = [frame.astype(np.float32) for frame in images]
    difference = np.abs(first - before).mean(axis=-1)
    mask = difference > 10
    if np.count_nonzero(mask) < 16:
        raise ValueError('Insufficient visible motion to verify image reset')
    before_error = float(difference[mask].mean())
    after_error = float(np.abs(first - after).mean(axis=-1)[mask].mean())
    if after_error >= before_error * .5:
        raise ValueError(f'Reset image did not recover: error {after_error} vs pre-reset {before_error}')
    return dict(restored=True, changed_pixels=int(mask.sum()), before_mae=before_error,
                after_mae=after_error, maximum_error_ratio=.5)


def attach_fixed_visuals(stage, body_paths, root_path):
    """Compose USD-only fixed links under their Newton parent before rendering.

    G1's USD splits head, palms and sensors into extra rigid links. MJCF folds
    these visuals into their parent body. Author native USD relocates and the
    fixed joint's local transform once; native renderer hierarchy updates then
    carry them with the parent. Referenced source layers are never edited.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    known = set(body_paths)
    extras = {str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(root_path))
              if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) not in known}
    joints = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        children, parents = joint.GetBody1Rel().GetTargets(), joint.GetBody0Rel().GetTargets()
        if not children or str(children[0]) not in extras:
            continue
        child = str(children[0])
        if (not prim.IsA(UsdPhysics.FixedJoint) or len(parents) != 1 or len(children) != 1
                or str(parents[0]) not in known or child in joints):
            raise ValueError(f'Unresolved USD-only visual body: {child}')
        matrices = []
        for pos, rot in ((joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                         (joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())):
            matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(rot))
            matrix.SetTranslateOnly(Gf.Vec3d(pos))
            matrices.append(matrix)
        # Gf uses row-vector transforms: J1 * B1 = J0 * B0.
        joints[child] = (str(parents[0]), matrices[1].GetInverse() * matrices[0], str(prim.GetPath()))
    if extras != set(joints):
        raise ValueError(f'USD visual bodies have no fixed Newton parent: {sorted(extras - set(joints))}')
    bindings = []
    for child, (parent, local, joint_path) in sorted(joints.items()):
        destination = parent + '/' + child.rsplit('/', 1)[-1]
        editor = Usd.NamespaceEditor(stage)
        if not editor.MovePrimAtPath(child, destination) or not editor.CanApplyEdits() or not editor.ApplyEdits():
            raise ValueError(f'Cannot attach fixed USD visual: {child}')
        prim = stage.GetPrimAtPath(destination)
        prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        prim.RemoveAPI(UsdPhysics.MassAPI)
        xform = UsdGeom.Xformable(prim)
        xform.MakeMatrixXform().Set(local)
        xform.SetResetXformStack(False)
        transform = Gf.Transform(local)
        quat = transform.GetRotation().GetQuat()
        bindings.append(dict(source=child, path=destination, parent=parent, joint=joint_path,
            local_pose=[*transform.GetTranslation(), *quat.GetImaginary(), quat.GetReal()]))
    return bindings


def renderer_config(profile, output):
    if profile == 'newton_warp':
        from isaaclab_newton.renderers import NewtonWarpRendererCfg
        return NewtonWarpRendererCfg()
    if profile == 'ovrtx':
        from isaaclab_ov.renderers import OVRTXRendererCfg
        from humanoid_newton.rendering.stage_dump import render_stage_dump_dir
        return OVRTXRendererCfg(log_level='info', log_file_path=str(output / 'ovrtx.log'),
                                temp_usd_dir=render_stage_dump_dir(output))
    if profile == 'isaac_rtx':
        from isaaclab_physx.renderers import IsaacRtxRendererCfg
        return IsaacRtxRendererCfg()
    raise ValueError(f'Unknown renderer: {profile}')
