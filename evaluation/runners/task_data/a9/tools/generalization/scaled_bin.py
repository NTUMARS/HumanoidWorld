"""The pedal bin uniformly scaled, for a9's C generalization cases (larger / smaller bin): derived at run time from
the registered asset articulated:project:eai_pedal_bin_001 into cache/scaled_assets (git-ignored); no asset file and
no registry entry is written or changed.

The rule is the project's for a scaled prop (src/humanoid_newton/assets/scaled_usd.py, the A10 generalization):
a uniform scale s baked into the geometry; every length x s (body, geom and inertial positions, box
sizes), masses unchanged (a bigger bin is not heavier), diagonal inertia x s^2 to stay consistent with the mass;
angles, the joint ranges, the 4.25 pedal-lid linkage, the pedal spring and the joint damping unchanged. The display is
the same file's rule: scaled_usd() on the asset's visual USD.

The bin stands with its back at the wall (1 mm off at the layout place), so it is scaled about the bottom centre of its
BACK, not about its origin: the files scale about the origin, and the loader moves the instance by BACK_M * (s - 1)
towards the pedal. The back then stands where the registered bin's back stands, for every draw of the bin's place.
(Scaled about the origin, the x1.15 bin started 2.2 cm inside the wall, and the reset's settle threw it 1.3 m into the
room.)

    scaled_mjcf(source_xml, s)   -> the cached MJCF (cache/scaled_assets/<stem>_x<s>_<digest>.xml)
    install(s)                   -> the scene loader takes the scaled MJCF and display for the scene's garbage_bin,
                                    moved by BACK_M * (s - 1) (wraps engine.scene_objects.add_mjcf_instance in this
                                    process; a9_gen_eval.py, and the renderer processes)
    prepare(scales)              -> both derived files of each scale, built before any rollout starts
                                    (a9_gen_eval.py --prepare-inputs)
    BACK_M                       -> the bin's back from its origin at s = 1

    .venv_sim/bin/python evaluation/runners/task_data/a9/tools/generalization/scaled_bin.py --check     # MuJoCo press / release test
"""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[6]
ASSET_ID = 'articulated:project:eai_pedal_bin_001'
SOURCE = REPO/'assets/articulated/project/eai_pedal_bin_001/physics/eai_pedal_bin.xml'
ALGORITHM = 'uniform_scaled_mjcf_v1'
BACK_M = .145  # garbage_main_back_collision_box: centre y -0.12, half 0.025 (the pedal is towards +y)
LENGTHS = dict(body=('pos',), geom=('pos', 'size'), inertial=('pos',), joint=('pos',), site=('pos', 'size'))


def _scaled(text, factor):
    return ' '.join(f'{float(v)*factor:.9g}' for v in text.split())


def scale_tree(root, s):
    """Scale an MJCF element tree in place (the module docstring's rule). Only what the bin's file uses is handled:
    another element with a length raises instead of passing unscaled."""
    for element in root.iter():
        if element.tag in ('mesh', 'hfield', 'tendon', 'slide') or element.get('fromto') is not None:
            raise ValueError(f'scaled_bin: <{element.tag}> with a length this tool does not scale')
        if element.tag == 'joint' and element.get('type', 'hinge') not in ('hinge',) and element.get('joint1') is None:
            raise ValueError(f"scaled_bin: joint type {element.get('type')} is not handled")
        for name in LENGTHS.get(element.tag, ()):
            if element.get(name) is not None:
                element.set(name, _scaled(element.get(name), s))
        if element.tag == 'inertial':
            if element.get('fullinertia') is not None:
                raise ValueError('scaled_bin: fullinertia is not handled')
            if element.get('diaginertia') is not None:
                element.set('diaginertia', _scaled(element.get('diaginertia'), s*s))


def scaled_mjcf(source=SOURCE, s=1., cache_dir=None):
    """Path of the MJCF ``source`` uniformly scaled by ``s`` (written once, then reused; atomic)."""
    s = float(s)
    source = Path(source).resolve()
    if s == 1.:
        return source
    if not s > 0:
        raise ValueError(f'scale must be positive: {s}')
    digest = hashlib.sha256(f'{ALGORITHM}/{s!r}/'.encode() + source.read_bytes()).hexdigest()[:20]
    cache = Path(cache_dir) if cache_dir is not None else REPO/'cache/scaled_assets'
    destination = cache/f'{source.stem}_x{s:g}_{digest}.xml'
    if destination.is_file():
        return destination
    tree = ET.parse(source)
    scale_tree(tree.getroot(), s)
    cache.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + destination.stem, suffix='.xml', dir=cache)
    os.close(fd)
    try:
        tree.write(temporary, encoding='utf-8', xml_declaration=True)
        with open(temporary, 'a') as stream:
            stream.write(f'\n<!-- {ALGORITHM}: {source.relative_to(REPO)} x {s:g} (lengths x s, masses unchanged, '
                         'diagonal inertia x s^2); derived, do not edit -->\n')
        os.chmod(temporary, 0o644)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination


def install(s):
    """From now on in this process the scene's garbage_bin loads scaled by ``s``: physics from scaled_mjcf(), display
    from scaled_usd() of the visual the loader was given. Returns the record of what the loader used."""
    from humanoid_newton.assets.scaled_usd import scaled_usd
    from humanoid_newton.engine import scene_objects
    from humanoid_newton.runtime.project_catalog import asset_file
    registered = Path(asset_file(ASSET_ID, 'physics_mjcf')).resolve()
    original = scene_objects.add_mjcf_instance
    record = dict(scale=float(s), asset_id=ASSET_ID, rule='lengths x s about the bottom centre of the back (the files '
                  'scale about the origin, the instance moves BACK_M * (s - 1) towards the pedal), masses unchanged, '
                  'diagonal inertia x s^2 (assets/scaled_usd.py rule); joints, linkage, spring and damping unchanged')

    def add_mjcf_instance(scene, path, visual, root, position, angles, **kwargs):
        if Path(path).resolve() == registered and str(root).endswith('/garbage_bin'):
            from scipy.spatial.transform import Rotation
            physics, display = scaled_mjcf(path, s), scaled_usd(visual, s)
            shift = Rotation.from_euler('xyz', angles, degrees=True).apply([0., BACK_M*(float(s) - 1.), 0.])
            layout = [float(v) for v in position]
            position = tuple(a + float(b) for a, b in zip(layout, shift))
            record.update(physics_mjcf=str(physics), visual_usd=str(display), root=str(root), layout_position_m=layout,
                          position_m=[round(v, 5) for v in position], back_m=BACK_M)
            path, visual = physics, display
        return original(scene, path, visual, root, position, angles, **kwargs)

    scene_objects.add_mjcf_instance = add_mjcf_instance
    return record


def prepare(scales):
    """The derived files of each scale (physics MJCF, display USD), built now: what install() would build at the first
    scene load. Returns their paths, relative to the repository."""
    from humanoid_newton.assets.scaled_usd import scaled_usd
    from humanoid_newton.runtime.project_catalog import asset_file
    physics, visual = asset_file(ASSET_ID, 'physics_mjcf'), asset_file(ASSET_ID, 'visual_usd')
    return {f'{float(s):g}': [str(Path(p).relative_to(REPO)) for p in (scaled_mjcf(physics, s), scaled_usd(visual, s))]
            for s in scales}


def press_test(path, force_n=None):
    """MuJoCo, the asset's own validation (asset.json mujoco_press_release): a downward force at the plate's front
    edge for 2 s, then released for 4 s. Returns the angles reached, the smallest force that opens the lid past
    45 deg, and the time the lid takes to shut."""
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_xml_path(str(path))
    pedal, cover = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ('pedal_hinge', 'cover_hinge'))
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'pedal')
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'pedal_collision_box')
    front = model.geom_pos[geom] + [0., model.geom_size[geom][1], model.geom_size[geom][2]]  # in the pedal body

    def run(force):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        peak, shut = [0., 0.], None
        steps = int(6./model.opt.timestep)
        for k in range(steps):
            t = k*model.opt.timestep
            data.qfrc_applied[:] = 0.
            if t < 2.:
                point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ front
                mujoco.mj_applyFT(model, data, np.array([0., 0., -force]), np.zeros(3), point, body, data.qfrc_applied)
            mujoco.mj_step(model, data)
            q = [float(data.qpos[model.jnt_qposadr[pedal]]), float(data.qpos[model.jnt_qposadr[cover]])]
            if t < 2.:
                peak = [max(peak[0], q[0]), max(peak[1], q[1])]
            elif shut is None and q[1] < np.radians(1.):
                shut = t - 2.
        return np.degrees(peak), shut

    full = force_n if force_n is not None else 80.
    peak, shut = run(full)
    lo, hi = 0., full
    for _ in range(12):
        mid = (lo + hi)/2
        if run(mid)[0][1] >= 45.:
            hi = mid
        else:
            lo = mid
    size = model.geom_size[geom]
    return dict(force_n=full, pedal_deg=round(float(peak[0]), 2), lid_deg=round(float(peak[1]), 2),
                lid_shut_after_s=None if shut is None else round(shut, 2), force_to_open_45deg_n=round(hi, 1),
                plate_m=[round(float(2*size[0]), 4), round(float(2*size[1]), 4)],
                plate_top_m=round(float(model.body_pos[body][2] + size[2]), 4))


if __name__ == '__main__':
    if '--check' in sys.argv:
        import json
        for scale in (1., 1.15, .85):
            p = scaled_mjcf(SOURCE, scale)
            print(f'x{scale:g}', p.relative_to(REPO), json.dumps(press_test(p)), flush=True)
