"""ODE-MLP (ODE policy) baseline of the Humanoid Benchmark (evaluation/baselines, after ODE Policy's G1 port,
github.com/NTUMARS/ODE-POLICY). Both G1 hand targets (measured and commanded)
use measured hand history and a 64-value motion token. The shared adapter
uses the current ego_view and chest frames, state44 and the row executed at t-1.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # evaluation/: the baselines package
from baselines.adapters import make_model  # noqa: E402
from baselines.data import CONTRACTS  # noqa: E402


def check_g1_config(config):
    """Reject incompatible motion, hand and history columns before allocating GPU memory."""
    contract = config['contract']
    spec = CONTRACTS.get(contract['name'])
    policy = config['policy']
    if (spec is None or spec.robot != 'g1' or spec.action_space != 'sonic_dfx6'
            or any(contract.get(key) != value for key, value in spec.to_dict().items())
            or contract.get('history', contract['action']) != [list(c) for c in spec.history_columns]):
        raise ValueError('ODEMLP requires the registered G1 state, cameras, action and executed history layout')
    if (policy['policy'] != 'ode_mlp' or policy['ode_body_dim'] != 64 or policy['n_cameras'] != 2
            or policy['state_dim'] != spec.state_dim or policy['action_dim'] != spec.action_dim):
        raise ValueError('Expected a G1 ODE-MLP with two cameras, state44, a 64-value token and action76')


class Model(make_model('ode_mlp')):
    def __init__(self, cfg):
        check_g1_config(json.loads((Path(cfg['checkpoint_path']) / 'config.json').read_bytes()))
        super().__init__(cfg)
