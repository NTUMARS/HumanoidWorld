"""Read the pinned G1 control data without importing motion-planning backends."""
import ast
import hashlib
import importlib.util
from pathlib import Path


def read_g1_contract(source: Path):
    tree = ast.parse(source.read_text())
    values = {}

    def literal(node):
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return literal(node.left) + literal(node.right)
        return ast.literal_eval(node)

    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.endswith('_JOINTS'):
                values[name] = literal(node.value)
    robot = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'G1Wholebody')
    init = next(n for n in robot.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    result = {'joint_names': values['WHOLE_BODY_JOINTS'],
              'hand_names': values['LEFT_HAND_JOINTS'] + values['RIGHT_HAND_JOINTS']}
    for node in init.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute):
            name = node.targets[0].attr
            if name in ('stiffness', 'damping', 'torque_limits'):
                result[name] = ast.literal_eval(node.value.args[0])
    cfg = next(n.value for n in robot.body if isinstance(n, ast.AnnAssign)
               and isinstance(n.target, ast.Name) and n.target.id == 'controller_cfg')
    for group in ('left_eef', 'right_eef'):
        hand_cfg = next(k.value for k in cfg.keywords if k.arg == group)
        result[group + '_close'] = literal(next(k.value for k in hand_cfg.keywords if k.arg == 'close_qpos'))
    if any(len(result[k]) != 43 for k in ('joint_names', 'stiffness', 'damping', 'torque_limits')):
        raise ValueError('Pinned G1 control contract must contain 43 joints')
    return result


def load_amo_policy(source_dir: Path, weights_dir: Path, joint_names):
    """Execute the unchanged standalone AMO module with its original weights."""
    for name in ('amo_jit.pt', 'adapter_jit.pt', 'adapter_norm_stats.pt'):
        pointer = (source_dir / name).read_text().splitlines()
        expected = next(line.removeprefix('oid sha256:') for line in pointer if line.startswith('oid sha256:'))
        with (weights_dir / name).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'AMO checkpoint differs from pinned source: {name}')
    spec = importlib.util.spec_from_file_location('humanoid_newton_original_amo', source_dir / 'AMO_Policy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # BASE_DIR is the upstream module's checkpoint locator. Redirect this one
    # module instance to the already-materialized, hash-verified data assets.
    module.BASE_DIR = str(weights_dir)
    return module.AMO_Policy(robot_type='g1_dex3_wholebody', device='cuda', joint_names=joint_names)
