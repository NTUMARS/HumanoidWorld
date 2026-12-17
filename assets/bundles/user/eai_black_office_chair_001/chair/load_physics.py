"""Create the existing Newton chair controller; recipient supplies the viewer."""
from pathlib import Path
from pxr import Usd
from chair_dynamics import ChairDynamics

def load(device='cpu'):
    root=Path(__file__).resolve().parent
    stage=Usd.Stage.Open(str(root/'chair.usda'))
    return stage, ChairDynamics(stage,device=device)
