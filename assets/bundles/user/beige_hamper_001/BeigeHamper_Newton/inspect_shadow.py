from pathlib import Path
import json
import numpy as np
from inspect_scan import read_ply
from render_cpu import render

ROOT=Path(__file__).resolve().parent
_,_,data=read_ply(ROOT/'hamper_original.ply')
d=np.array(data)
s=json.loads((ROOT/'selection.json').read_text())
origin=np.array(s['origin_source']);r=np.array(s['local_to_source_rotation'])
p=(d[:,:3]-origin)@r
rgb=np.clip(.5+.28209479177387814*d[:,6:9],0,1)
# Restrict the display correction to neutral/blue dark splats below the fabric.
mask=(p[:,2]<.055)&(rgb.mean(1)<.36)&((rgb[:,0]-rgb[:,2])<.08)
print('masked',int(mask.sum()),'bounds',p[mask].min(0),p[mask].max(0),flush=True)
np.save(ROOT/'shadow_display_mask.npy',mask)
clean=d.copy();clean[mask,9]=-80
for label,points in [('before',d),('after',clean)]:
    for view,eye in [('front',(.82,-1.05,.50)),('back',(-.82,1.05,.50))]:
        render(points,ROOT/f'qa/shadow_{label}_{view}.png',np.array(eye)@r.T+origin,np.array([0,0,.23])@r.T+origin,size=(1000,1000),fov=35,background=(.95,.95,.95))
