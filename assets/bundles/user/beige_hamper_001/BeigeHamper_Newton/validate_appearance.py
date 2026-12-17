"""Check opaque coverage and scan integrity without rerunning unchanged physics."""
from runtime_setup import configure
configure()
from pathlib import Path
import json,hashlib
import numpy as np
from pxr import Usd,UsdGeom,UsdUtils
from gaussian_skin import GaussianSkin
from cloth_backing import backing_vertices
ROOT=Path(__file__).resolve().parent

def intersects(v,f,o,d):
    t=v[f];e1=t[:,1]-t[:,0];e2=t[:,2]-t[:,0]
    p=np.cross(d,e2);det=(e1*p).sum(1);valid=np.abs(det)>1e-10
    inv=np.zeros_like(det);inv[valid]=1/det[valid]
    offset=o-t[:,0];u=(offset*p).sum(1)*inv;q=np.cross(offset,e1)
    w=(d*q).sum(1)*inv;distance=(e2*q).sum(1)*inv
    return bool(np.any(valid&(u>=-1e-6)&(w>=-1e-6)&(u+w<=1.000001)&(distance>0)&(distance<2)))

asset=ROOT/'BeigeHamper_Deformable.usd';skin=GaussianSkin(asset);stage=Usd.Stage.Open(str(asset))
raw_sha=hashlib.sha256(skin.raw[:40200].tobytes()).hexdigest()
assert raw_sha=='ded63554b9bf749e465145c55be0ca6740c183e28b9481646c4d9ce9687935a9'
back=UsdGeom.Mesh(stage.GetPrimAtPath('/Hamper/ClothOpaqueBacking'))
assert np.array_equal(np.array(back.GetPointsAttr().Get()),backing_vertices(skin.v,skin.f))
assert list(back.GetDisplayOpacityAttr().Get())==[1.]
_,assets,missing=UsdUtils.ComputeAllDependencies(str(asset));assert not assets and not missing
report={'raw_scan_records_preserved':True,'usd_standalone':True,'backing_opacity':1.,'views':{}}
for tag,v in [('rest',skin.v),('filled',np.load(ROOT/'deformable_filled_state.npz')['vertices'][:len(skin.v)])]:
    backv=backing_vertices(v,skin.f);passed=0
    for angle in np.linspace(.031,2*np.pi+.031,16,endpoint=False):
        d=-np.array([np.cos(angle),np.sin(angle),0.])
        for z in np.linspace(.10,.54,8):
            o=-d*1.2;o[2]=z;assert intersects(backv,skin.f,o,d);passed+=1
    bottom=0
    for x in np.linspace(-.1,.1,5):
        for y in np.linspace(-.07,.07,5):
            assert intersects(backv,skin.f,np.array([x,y,-1.]),np.array([0.,0.,1.]));bottom+=1
    report['views'][tag]={'side_rays_occluded':passed,'bottom_rays_occluded':bottom}
report['limitations']='Finite sampled ray checks; appearance lining is inferred, original source unchanged.'
(ROOT/'appearance_validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
