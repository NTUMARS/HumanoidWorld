from scipy.spatial.transform import Rotation
from pxr import Gf,UsdGeom
def apply_head_pitch(stage,delta_deg):
 if not delta_deg: return False
 matches=[p for p in stage.Traverse() if p.IsA(UsdGeom.Camera) and p.GetName()=='head_camera']
 if len(matches)!=1: raise ValueError('expected exactly one head camera')
 ops=[o for o in UsdGeom.Xformable(matches[0]).GetOrderedXformOps() if o.GetOpType()==UsdGeom.XformOp.TypeOrient]
 if len(ops)!=1: raise ValueError('expected exactly one head camera orient')
 quat=ops[0].Get()
 if quat is None:raise ValueError('head camera orientation not authored')
 im=quat.GetImaginary()
 q=Rotation.from_quat([im[0],im[1],im[2],quat.GetReal()])
 x,y,z,w=(q*Rotation.from_euler('x',float(delta_deg),degrees=True)).as_quat()
 ops[0].Set(Gf.Quatd(float(w),float(x),float(y),float(z)))
 return True
