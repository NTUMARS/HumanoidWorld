"""Convert the G1 + INSPIRE robot MJCF kinematic tree to URDF for the cuRobo arm planner.

Step 1 of the planner model (``assets/robots/g1/planning/``, docs/unitree_g1/01_body_and_motors.md):
``mjcf_to_urdf.py`` -> ``check_urdf_fk.py`` -> ``make_curobo_g1_config.py`` -> ``check_urdf_fk.py --spheres``, all in
``.venv_sim``. Moved from ``evaluation/runners/`` because it produces a registered production asset.

Uses the compiled MuJoCo model so defaults are resolved. Collision geoms (contype/conaffinity nonzero) become URDF
collision meshes; mimic equalities become URDF <mimic>. Inertials are omitted: cuRobo needs kinematics only.

Mesh frames: MuJoCo re-centres each mesh's vertices into the mesh's own frame (``mesh_pos``, ``mesh_quat``: centroid
and principal axes) and compiles the geom pose for those re-centred vertices. The file's vertices therefore sit at
geom pose * inverse(mesh pose), which is the URDF origin written here (writing the compiled geom pose directly
would apply the re-centring twice).
"""
import argparse
from pathlib import Path
from xml.sax.saxutils import quoteattr

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MJCF = ('whole_body_controller/gear_sonic/data/robot_model/model_data/g1/'
                'g1_29dof_with_inspire_official_hand.xml')  # registered inspire_controller_mjcf


def rpy(quat_wxyz):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(quat_wxyz, float))
    r = m.reshape(3, 3)
    # URDF rpy is extrinsic XYZ: R = Rz(y) Ry(p) Rx(r).
    pitch = np.arcsin(-np.clip(r[2, 0], -1, 1))
    if abs(np.cos(pitch)) > 1e-9:
        return np.arctan2(r[2, 1], r[2, 2]), pitch, np.arctan2(r[1, 0], r[0, 0])
    return np.arctan2(-r[1, 2], r[1, 1]), pitch, 0.


def origin(pos, quat):
    return (f'<origin xyz="{" ".join(f"{v:.9g}" for v in pos)}" '
            f'rpy="{" ".join(f"{v:.9g}" for v in rpy(quat))}"/>')


def mesh_file_pose(model, g):
    """Pose (pos, quat wxyz) of a mesh geom's file frame in its body: geom pose * inverse(mesh pose)."""
    k = model.geom_dataid[g]
    inverse = np.zeros(4)
    mujoco.mju_negQuat(inverse, model.mesh_quat[k])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, model.geom_quat[g], inverse)
    offset = np.zeros(3)
    mujoco.mju_rotVecQuat(offset, model.mesh_pos[k], quat)
    return model.geom_pos[g] - offset, quat


def convert(mjcf, relative_to=None):
    """URDF text; mesh paths relative to ``relative_to`` when given (the repository root for registered assets)."""
    mjcf = Path(mjcf).resolve()
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    mesh_dir = mjcf.parent/'meshes'
    name = lambda kind, i: mujoco.mj_id2name(model, kind, i)  # noqa: E731
    mimic = {}
    for e in range(model.neq):
        if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
            coef = model.eq_data[e][:5]
            assert coef[0] == 0 and not coef[2:].any(), 'Only linear mimic supported'
            mimic[model.eq_obj1id[e]] = (model.eq_obj2id[e], coef[1])
    out = [f'<robot name={quoteattr(name(mujoco.mjtObj.mjOBJ_BODY, 1))}>']
    for b in range(1, model.nbody):
        link = name(mujoco.mjtObj.mjOBJ_BODY, b)
        out.append(f'  <link name={quoteattr(link)}>')
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != b or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
                continue
            mesh = model.mesh(model.geom_dataid[g])
            path = model.paths[model.mesh_pathadr[mesh.id]:].split(b'\0')[0].decode()
            path = (mesh_dir/path).resolve()
            if relative_to is not None:
                path = path.relative_to(Path(relative_to).resolve())
            scale = model.mesh_scale[mesh.id]
            scaled = '' if np.allclose(scale, 1.) else f' scale="{" ".join(f"{v:.9g}" for v in scale)}"'
            geo = f'<geometry><mesh filename={quoteattr(str(path))}{scaled}/></geometry>'
            pose = origin(*mesh_file_pose(model, g))
            out.append(f'    <visual>{pose}{geo}</visual>')
            out.append(f'    <collision>{pose}{geo}</collision>')
        out.append('  </link>')
        parent = model.body_parentid[b]
        if parent == 0:
            continue  # pelvis is the URDF root; its free joint is the floating base.
        joints = [j for j in range(model.njnt) if model.jnt_bodyid[j] == b]
        assert len(joints) <= 1, f'{link}: multiple joints'
        head = origin(model.body_pos[b], model.body_quat[b])
        pl = quoteattr(name(mujoco.mjtObj.mjOBJ_BODY, parent))
        if not joints:
            out.append(f'  <joint name={quoteattr(link + "_fixed")} type="fixed">{head}'
                       f'<parent link={pl}/><child link={quoteattr(link)}/></joint>')
            continue
        j = joints[0]
        assert model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not model.jnt_pos[j].any()
        low, high = model.jnt_range[j]
        extra, velocity = '', 10.
        if j in mimic:
            src, gain = mimic[j]
            velocity *= max(1., abs(gain))  # cuRobo rejects mimics slower than their source.
            # cuRobo also rejects mimics whose range is narrower than gain x source range. The vendor
            # RH56DFX thumb distal limit (0.431 rad) is 0.018 rad short of 0.858 x 0.523; widen here only.
            span = sorted(gain*model.jnt_range[src])
            if span[1] > high:
                high = span[1] + 1e-3  # 1 mrad margin: cuRobo's check is not rounding-safe
            if span[0] < low:
                low = span[0] - 1e-3
            extra = f'<mimic joint={quoteattr(name(mujoco.mjtObj.mjOBJ_JOINT, src))} multiplier="{gain:.9g}" offset="0"/>'
        out.append(f'  <joint name={quoteattr(name(mujoco.mjtObj.mjOBJ_JOINT, j))} type="revolute">{head}'
                   f'<parent link={pl}/><child link={quoteattr(link)}/>'
                   f'<axis xyz="{" ".join(f"{v:.9g}" for v in model.jnt_axis[j])}"/>'
                   f'<limit lower="{low:.9g}" upper="{high:.9g}" effort="100" velocity="{velocity:.9g}"/>{extra}</joint>')
    out.append('</robot>')
    return '\n'.join(out) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mjcf', type=Path, default=REPO/DEFAULT_MJCF)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--absolute-paths', action='store_true', help='absolute mesh paths (default: repository-relative)')
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(convert(args.mjcf, None if args.absolute_paths else REPO))
    print(args.output)


if __name__ == '__main__':
    main()
