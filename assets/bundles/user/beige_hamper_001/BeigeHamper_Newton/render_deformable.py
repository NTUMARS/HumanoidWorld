from pathlib import Path
import numpy as np
from gaussian_skin import GaussianSkin
from render_cpu import render
ROOT=Path(__file__).resolve().parent
s=GaussianSkin()
for tag in ['rest','filled']:
    v=s.v if tag=='rest' else np.load(ROOT/f'deformable_{tag}_state.npz')['vertices'][:len(s.v)]
    d=s.records_for_render(v)
    for name,eye,target in [('front',[.86,-1.12,.74],[0,0,.30]),('lower',[-1.02,-.65,-.10],[0,0,.21])]:
        render(d,ROOT/f'qa/deformable_{tag}_{name}.png',np.array(eye)@s.rotation.T+s.origin,np.array(target)@s.rotation.T+s.origin,size=(1000,1000),fov=42,background=(.95,.95,.95))
