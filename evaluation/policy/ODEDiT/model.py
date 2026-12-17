"""ODEDiT baseline of the Humanoid Benchmark: a checkpoint of evaluation/baselines/train.py --policy ode_dit, served by the shared
adapter evaluation/baselines/adapters.py (current ego_view + chest frames and state44 -> a chunk of action76).
Train one with evaluation/train.py --policy ode_dit; it is then evaluated as --policy ODEDiT/<name>.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # evaluation/: the baselines package
from baselines.adapters import make_model  # noqa: E402

Model = make_model('ode_dit')
