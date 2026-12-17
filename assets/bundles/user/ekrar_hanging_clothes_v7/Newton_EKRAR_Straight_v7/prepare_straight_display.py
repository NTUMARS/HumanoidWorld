"""Create an appearance rest reference without modifying any physical parameter."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
from pxr import Usd
from ekrar_scene import EkrarScene
ROOT=Path(__file__).resolve().parent
pose=np.load(ROOT/'ekrar_validation/settled_start.npz')
placements=json.loads((ROOT/'ekrar_validation/placements.json').read_text());refs={};config={}
hooks=EkrarScene().hooks
for i,p in enumerate(placements):
    name=p['name'];r=Rotation.from_quat(p['rotation_xyzw']).as_matrix()
    refs[name]=((pose['positions'][i*1272:(i+1)*1272]-p['offset_m'])@r).astype(np.float32)
    stage=Usd.Stage.Open((ROOT/name/(name+'.usd')).as_posix())
    source=np.asarray(stage.GetPrimAtPath('/Garment/ScanFrame/Gaussians').GetAttribute('cloth:gaussianRestMeshPoints').Get())
    top=source[-24:];contact=top[top[:,1].argmax()]
    tilt=Rotation.from_euler('x',-15,degrees=True).as_matrix();h=hooks[i]
    target=np.array(h['end'])-.005*np.array(h['axis'])+[0,0,h['radius_m']+.0025]
    offset=target-r@tilt@contact
    config[name]=dict(appearance_rotation_local=tilt.tolist(),appearance_translation_local_m=((offset-p['offset_m'])@r).tolist(),method='Original scan appearance follows relative motion of the previously validated Newton proxy. Crown keeps its native shape; no change to physical mesh, parameters or active nodes. After departure from support, smoothly return to deformable floor-contact display. Contact proxy remains an approximation and differs from the visible scan.')
np.savez(ROOT/'straight_display_reference.npz',**refs)
(ROOT/'straight_display.json').write_text(json.dumps(config,indent=2))
print('STRAIGHT_DISPLAY_PREPARED')
