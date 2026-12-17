"""Four inferred round support legs, independently reversible from original scan records."""
from runtime_setup import configure
configure()
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdVol,UsdGeom,Sdf,Vt
from inspect_scan import read_ply
ROOT=Path(__file__).resolve().parent

def author():
    _,_,raw=read_ply(ROOT/'hamper_original.ply');raw=np.array(raw)
    s=json.loads((ROOT/'selection.json').read_text());o=np.array(s['origin_source']);r=np.array(s['local_to_source_rotation'])
    p=(raw[:,:3]-o)@r;rgb=np.clip(.5+.28209479177387814*raw[:,6:9],0,1)
    mask=np.zeros(len(raw),bool);points=[];colors=[];scales=[];rotations=[];alpha=[];axes=[]
    radius=.0055
    for sx in [-1,1]:
        for sy in [-1,1]:
            a=np.array([sx*(.228-.016*.006/.552),sy*.103,.006]);b=np.array([sx*.212,sy*.103,.552]);axis=(b-a)/np.linalg.norm(b-a)
            t=np.clip((p-a)@axis,0,np.linalg.norm(b-a));distance=np.linalg.norm(p-(a+t[:,None]*axis),axis=1)
            mask|=(distance<.014)&(p[:,2]<.529)
            donor=(distance<.008)&(p[:,2]>.06)&(p[:,2]<.52)&(rgb[:,0]-rgb[:,2]>.04)&(raw[:,9]>.0)&(rgb.mean(1)>.45)
            color=np.quantile(rgb[donor],.80,axis=0) if donor.sum()>5 else np.array([.76,.71,.62])
            u=np.cross(axis,[0,1,0]);u/=np.linalg.norm(u);v=np.cross(axis,u)
            for z in np.arange(.006,.552,.0027):
                center=a+(z-a[2])/axis[2]*axis
                fade=np.clip((.552-z)/.018,0,1)
                for phi in np.arange(24)*2*np.pi/24:
                    normal=np.cos(phi)*u+np.sin(phi)*v;tangent=-np.sin(phi)*u+np.cos(phi)*v
                    points.append(center+radius*normal)
                    shade=.96+.04*max(0,float(normal@np.array([.4,-.5,.2])))
                    colors.append(np.clip(color*shade,0,1));scales.append([.00125,.0019,.00048]);alpha.append(np.clip(fade*.995,.002,.995))
                    rotations.append(np.stack([tangent,axis,normal],axis=1))
            for polar in np.linspace(np.pi/2,np.pi,8):
                for phi in np.arange(24)*2*np.pi/24:
                    normal=np.sin(polar)*(np.cos(phi)*u+np.sin(phi)*v)+np.cos(polar)*axis
                    points.append(a+radius*normal);colors.append(color*.93);scales.append([.001,.001,.001]);alpha.append(.995);rotations.append(np.eye(3))
            axes.append([a.tolist(),b.tolist()])
    points=np.array(points);colors=np.array(colors);rotations=np.array(rotations)
    # Ensure proper rotations: cylinder basis can be left handed depending on axis order.
    bad=np.linalg.det(rotations)<0;rotations[bad,:,0]*=-1
    world_rot=r[None]@rotations;q=Rotation.from_matrix(world_rot).as_quat()
    patch=np.zeros((len(points),17),np.float32);patch[:,:3]=points@r.T+o
    patch[:,6:9]=(colors-.5)/.28209479177387814;alpha=np.array(alpha);patch[:,9]=np.log(alpha/(1-alpha))
    patch[:,10:13]=np.log(scales);patch[:,13:17]=q[:,[3,0,1,2]]
    np.save(ROOT/'feet_completion_points.npy',patch);np.save(ROOT/'feet_display_mask.npy',mask)
    combined=mask|np.load(ROOT/'repair_display_mask.npy');opacity=1/(1+np.exp(-raw[:,9]));opacity[combined]=0
    stage=Usd.Stage.Open(str(ROOT/'BeigeHamper.usd'));root=stage.GetDefaultPrim()
    vset=stage.GetPrimAtPath('/Hamper/ScanFrame/Gaussians').GetVariantSets().GetVariantSet('scanAppearance');vset.SetVariantSelection('repaired')
    with vset.GetVariantEditContext():stage.GetPrimAtPath('/Hamper/ScanFrame/Gaussians').GetAttribute('opacities').Set(Vt.FloatArray.FromNumpy(opacity))
    finish=root.GetVariantSets().GetVariantSet('assetFinish');finish.SetVariantSelection('repaired')
    with finish.GetVariantEditContext():
        g=UsdVol.ParticleField3DGaussianSplat.Define(stage,'/Hamper/ScanFrame/FeetCompletion').GetPrim()
        for name,kind,value in [
            ('positions',Sdf.ValueTypeNames.Point3fArray,Vt.Vec3fArray.FromNumpy(patch[:,:3].copy())),
            ('scales',Sdf.ValueTypeNames.Float3Array,Vt.Vec3fArray.FromNumpy(np.exp(patch[:,10:13]))),
            ('orientations',Sdf.ValueTypeNames.QuatfArray,Vt.QuatfArray.FromNumpy(q.astype(np.float32))),
            ('opacities',Sdf.ValueTypeNames.FloatArray,Vt.FloatArray.FromNumpy(alpha.astype(np.float32))),
            ('radiance:sphericalHarmonicsDegree',Sdf.ValueTypeNames.Int,0),
            ('radiance:sphericalHarmonicsCoefficients',Sdf.ValueTypeNames.Float3Array,Vt.Vec3fArray.FromNumpy(patch[:,6:9].copy()))]:g.CreateAttribute(name,kind).Set(value)
        g.SetCustomDataByKey('provenance','Reconstructed four round rigid legs; scan-fitted axes and source tube colors. Not original captured points.')
        UsdGeom.Boundable(g).CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([patch[:,:3].min(0)-.01,patch[:,:3].max(0)+.01],np.float32)))
    stage.GetRootLayer().Save()
    report={'status':'INFERRED_RECONSTRUCTION','count':len(patch),'leg_count':4,'radius_m':radius,'axes_local_m':axes,
            'original_leg_points_hidden':int(mask.sum()),'combined_source_display_mask':int(combined.sum()),
            'raw_records_deleted_or_modified':0,'material':'Color sampled independently from each scanned tube; analytic round surface with mild fixed appearance shading.',
            'restore':'BeigeHamper_Original.usda; or assetFinish=sourceOnly and scanAppearance=original.'}
    (ROOT/'feet_repair.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2),flush=True)
    return patch

if __name__=='__main__':author()
