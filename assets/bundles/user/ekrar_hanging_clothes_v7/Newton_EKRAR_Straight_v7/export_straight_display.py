from types import SimpleNamespace
import numpy as np
from ekrar_scene import ROOT,EkrarScene
class Array:
    def __init__(self,value):self.value=value
    def numpy(self):return self.value
scene=EkrarScene();gs=scene.make_garments();p=np.load(ROOT/'ekrar_validation/settled_start.npz')
for i,g in enumerate(gs):
    g.start=i*len(g.v);g.end=g.start+len(g.v);g.fold_binding.contact_pose=p['body_q'][0]
sim=SimpleNamespace(garments=gs,a=SimpleNamespace(body_q=Array(p['body_q']),particle_q=Array(p['positions'])))
scene.export_scene(sim)
print('STRAIGHT_DISPLAY_USD_EXPORTED')
