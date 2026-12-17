"""Run a debug probe on the G1 before the rev_1_0 switch, for old-vs-new comparisons (debug only).

`old` = the official-hand MJCF before the switch (old waist/torso, uniform armature 0.01,
hip roll 88 N m), the SONIC config with hip roll 88 N m, and a cuRobo config fitted to that MJCF.
`prepare_old()` builds these under OLD_DIR; `use_old_robot()` points the registered robot files at them.
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OLD_DIR = REPO / 'results/outputs/robot_compare_20261018/old_robot'
OLD_MJCF = OLD_DIR / 'g1_29dof_with_inspire_official_hand_old_body.xml'
OLD_CONFIG = OLD_DIR / 'g1_29dof_sonic_model12_inspire_old_motors.yaml'
OLD_CUROBO = OLD_DIR / 'curobo/g1_29dof_inspire_official_curobo.yml'
BACKUP = REPO / 'results/outputs/g1_rev_1_0_switch_20261017/before_g1_29dof_with_inspire_official_hand.xml'
MODEL_DIR = REPO / 'whole_body_controller/gear_sonic/data/robot_model/model_data/g1'
CONFIG = 'whole_body_controller/gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12_inspire.yaml'
FILES = {('robot:g1', 'inspire_controller_mjcf'): OLD_MJCF, ('robot:g1', 'inspire_controller_config'): OLD_CONFIG}


def prepare_old():
    """Write the old MJCF (meshes linked from the model folder), the old SONIC config and its cuRobo files."""
    OLD_DIR.mkdir(parents=True, exist_ok=True)
    text = BACKUP.read_text()
    assert text.count('meshdir="meshes"') == 1 and 'rev_1_0' not in text
    OLD_MJCF.write_text(text)
    for folder in ('meshes', 'inspire_hand', 'inspire_official'):  # mesh paths are relative to the MJCF
        if not (OLD_DIR / folder).exists():
            (OLD_DIR / folder).symlink_to(MODEL_DIR / folder)
    # The committed config predates the hip roll 139 N m change; nothing else differs.
    OLD_CONFIG.write_bytes(subprocess.run(['git', 'show', f'HEAD:{CONFIG}'], cwd=REPO, check=True,
                                          capture_output=True).stdout)
    urdf = OLD_CUROBO.with_name('g1_29dof_inspire_official_old_body.urdf')
    urdf.parent.mkdir(exist_ok=True)
    env = {'PYTHONPATH': f'{REPO}:{REPO / "src"}'}
    run = lambda *cmd, **kw: subprocess.run([str(c) for c in cmd], cwd=REPO, check=True, **kw)
    run(REPO / '.venv_sim/bin/python', REPO / 'infra/assets/mjcf_to_urdf.py', '--mjcf', OLD_MJCF, '--output', urdf, env=env)
    run(REPO / '.venv_sim/bin/python', REPO / 'infra/assets/check_urdf_fk.py', '--mjcf', OLD_MJCF, '--urdf', urdf, env=env)
    for output, extra in ((OLD_CUROBO, []), (OLD_CUROBO.with_name(OLD_CUROBO.stem + '_tilt10.yml'),
                                             ['--waist-tilt-limit-rad', '0.17453292519943295'])):
        run(REPO / '.venv_sim/bin/python', REPO / 'infra/assets/make_curobo_g1_config.py', '--urdf', urdf,
            '--output', output, '--report', OLD_CUROBO.with_name('sphere_fit_report.yml'),
            '--hand-tolerance-m', '0.005', *extra, env=env)


def use_old_robot():
    """Resolve the registered G1 controller MJCF and SONIC config to the old robot in this process."""
    from humanoid_newton.runtime import project_catalog
    if not all(path.exists() for path in (*FILES.values(), OLD_CUROBO)):
        raise FileNotFoundError(f'Run {__file__} first to build the old robot files')
    original = project_catalog.asset_file

    def asset_file(asset_id, field, repo_root=project_catalog.REPO_ROOT):
        return FILES.get((asset_id, field)) or original(asset_id, field, repo_root)
    for module in list(sys.modules.values()):  # modules that imported the function by name
        if getattr(module, 'asset_file', None) is original:
            module.asset_file = asset_file


if __name__ == '__main__':
    prepare_old()
    print('old robot files in', OLD_DIR)
