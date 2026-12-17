"""FLASH (Bai et al., NeurIPS 2026; NTUMARS/FLASH-Policy @ f47e490) baseline of the Humanoid Benchmark: one checkpoint
of evaluation/baselines/train.py --policy flash with the g1_sonic_dfx6 contract, served by the shared adapter
evaluation/baselines/adapters.py (current ego_view + chest frames, state44 and the executed-action history ->
16 rows of action76 at 30 Hz from the query frame; evaluation/baselines/flash.py).
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # evaluation/: the baselines package
from baselines.adapters import make_model  # noqa: E402

Model = make_model('flash')
