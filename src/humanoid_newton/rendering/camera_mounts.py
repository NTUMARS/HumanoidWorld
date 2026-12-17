"""Registered G1 D455 camera mounts: optical poses for the camera sensors and display geometry for renders.

The mounts live in `assets/robots/g1/asset.json` (`camera_mounts`): device and bracket poses on the rev_1_0
torso_link from the team CAD. Display geometry is the official Isaac D455 asset plus the CAD brackets in the
robot's black finish; it is visual only (no collision, no mass), like the other MJCF display meshes.
"""
import numpy as np

ROBOT_ASSET = 'robot:g1'
# USD camera axes in the device frame (device: +x view, +z up; camera: -z view, +y up, +x right).
OPTICAL_TO_DEVICE = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])


def camera_mounts():
    from humanoid_newton.runtime.project_catalog import asset_metadata
    return asset_metadata(ROBOT_ASSET)['camera_mounts']


def _rotation(wxyz):
    from scipy.spatial.transform import Rotation
    w, x, y, z = wxyz
    return Rotation.from_quat([x, y, z, w])


def optical_pose(name):
    """Colour-imager pose of mount `name` in the torso_link frame, as (position m, scipy Rotation) of a
    USD camera. `image_rotation_deg` turns the image about the optical axis (180 for the inverted chest
    mount, so the rendered image is upright)."""
    from scipy.spatial.transform import Rotation
    mount = camera_mounts()['mounts'][name]
    device = _rotation(mount['device_quaternion_wxyz'])
    position = np.asarray(mount['device_position_m']) + device.apply(mount['color_imager_offset_m'])
    rotation = (device * Rotation.from_matrix(OPTICAL_TO_DEVICE)
                * Rotation.from_euler('z', mount['image_rotation_deg'], degrees=True))
    return position, rotation


def attach_camera_mounts(stage, robot_root):
    """Add every registered D455 and its black bracket under `{robot_root}/torso_link` (display only)."""
    import trimesh
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt
    from humanoid_newton.runtime.project_catalog import asset_file
    from .g1_finish import bind_finish
    torso = stage.GetPrimAtPath(f'{robot_root}/torso_link')
    if not torso:
        raise ValueError(f'No torso_link under {robot_root}; camera mounts need the G1 display prims')
    config = camera_mounts()
    scale = float(config['bracket_stl_unit_m'])
    device_usd = str(asset_file(ROBOT_ASSET, 'd455_usd'))
    for name, mount in config['mounts'].items():
        prefix = f'{torso.GetPath()}/{name}_d455'
        device = UsdGeom.Xform.Define(stage, prefix)
        device.AddTranslateOp().Set(Gf.Vec3d(*mount['device_position_m']))
        device.AddOrientOp().Set(Gf.Quatf(*mount['device_quaternion_wxyz']))
        device.GetPrim().GetReferences().AddReference(device_usd)  # default prim /Root
        # Display only: the asset's own rigid body and mass would become a parentless physics body.
        for prim in Usd.PrimRange(device.GetPrim()):
            for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI, UsdPhysics.CollisionAPI):
                if prim.HasAPI(api):
                    prim.RemoveAPI(api)
        bracket = UsdGeom.Xform.Define(stage, f'{prefix}_bracket')
        bracket.AddTranslateOp().Set(Gf.Vec3d(*mount['bracket_position_m']))
        bracket.AddOrientOp().Set(Gf.Quatf(*mount['bracket_quaternion_wxyz']))
        source = trimesh.load(asset_file(ROBOT_ASSET, mount['bracket_field']), force='mesh')
        mesh = UsdGeom.Mesh.Define(stage, f'{prefix}_bracket/mesh')
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(source.vertices*scale, dtype=np.float32)))
        mesh.CreateFaceVertexCountsAttr([3]*len(source.faces))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(source.faces, dtype=np.int32).ravel()))
        mesh.CreateSubdivisionSchemeAttr('none')
        if config['bracket_finish'] != 'black':
            raise ValueError(f"Unsupported bracket finish {config['bracket_finish']!r}")
        bind_finish(stage, mesh.GetPrim(), range(len(source.faces)), 'dark', 'bracket')
