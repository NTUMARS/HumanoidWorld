"""Non-destructive bottom completion: source-derived colors on an inferred fabric sheet."""
from runtime_setup import configure
configure()
from pathlib import Path
import hashlib, json
import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter
from pxr import Usd, UsdGeom, UsdVol, Sdf, Vt
from inspect_scan import read_ply

ROOT=Path(__file__).resolve().parent

def generate():
    _,names,raw=read_ply(ROOT/'hamper_original.ply');raw=np.array(raw)
    s=json.loads((ROOT/'selection.json').read_text());o=np.array(s['origin_source']);r=np.array(s['local_to_source_rotation'])
    p=(raw[:,:3]-o)@r;rgb=np.clip(.5+.28209479177387814*raw[:,6:9],0,1)
    alpha=1/(1+np.exp(-raw[:,9]));scale=np.exp(raw[:,10:13])
    # Identify the four real support feet from warm opaque scan points close to the floor.
    feet=[]
    for sx in [-1,1]:
        for sy in [-1,1]:
            take=(p[:,2]<.025)&(p[:,2]>-.002)&(p[:,0]*sx>.18)&(p[:,1]*sy>.065)&(alpha>.7)&(rgb[:,0]-rgb[:,2]>.055)
            feet.append(np.median(p[take,:2],axis=0))
    feet=np.array(feet)
    foot_distance=np.linalg.norm(p[:,None,:2]-feet[None],axis=2).min(1)
    dark=(p[:,2]<.065)&(rgb.mean(1)<.36)&((rgb[:,0]-rgb[:,2])<.08)
    lower_remnant=(p[:,2]<.043)&(foot_distance>.010)
    floor_streak=(p[:,2]<.029)&((scale.max(1)>.006)|(p[:,2]<-.002))
    color_floater=((rgb[:,2]-rgb[:,0]>.06)|((rgb[:,1]-rgb[:,0]>.09)))&(alpha<.98)
    rotation=Rotation.from_quat(raw[:,[14,15,16,13]]).as_matrix()
    normals=rotation[np.arange(len(raw)),:,np.argmin(scale,axis=1)]@r
    incomplete_underside=(p[:,2]<.064)&(np.abs(normals[:,2])>.65)&(foot_distance>.012)
    mask=dark|lower_remnant|floor_streak|color_floater|incomplete_underside
    # Low orbit views expose long covariance tails below the base, not just low centers.
    local_axes=r.T[None]@rotation
    sigma_z=np.sqrt(np.sum((local_axes[:,2,:]*scale)**2,axis=1))
    trailing=(p[:,2]<.105)&(p[:,2]-2.5*sigma_z<.033)&(foot_distance>.013)
    purple_seam=(p[:,2]<.085)&(rgb[:,0]-rgb[:,2]<.035)&(foot_distance>.013)
    mask|=trailing|purple_seam
    # Bottom outline follows the scan-fitted rim used by the existing hollow collision base.
    fit=json.loads((ROOT/'collision_fit.json').read_text())
    theta=np.array(fit['angles']);rad=np.array(fit['radii'])[0]
    rim=np.stack([np.cos(theta)*rad,np.sin(theta)*rad],axis=1)
    hull=ConvexHull(rim);poly=rim[hull.vertices]
    step=.0024
    xx,yy=np.meshgrid(np.arange(poly[:,0].min(),poly[:,0].max()+step,step),np.arange(poly[:,1].min(),poly[:,1].max()+step,step))
    xy=np.c_[xx.ravel(),yy.ravel()]
    inside=np.all(xy@hull.equations[:,:2].T+hull.equations[:,2]<-.001,axis=1);xy=xy[inside]
    # Transfer a continuous side-cloth patch. No new image or invented high-frequency weave.
    donor=(p[:,2]>.105)&(p[:,2]<.43)&(np.abs(p[:,0])<.18)&(p[:,1]<-.075)&(alpha>.3)&(rgb[:,0]-rgb[:,2]>.06)&(rgb.mean(1)>.40)&(scale.max(1)<.020)
    ids=np.flatnonzero(donor)
    uv=p[ids][:,[0,2]]
    allxy=np.c_[xx.ravel(),yy.ravel()]
    target=np.c_[allxy[:,0]*.8,.115+(allxy[:,1]-poly[:,1].min())/np.ptp(poly[:,1])*.28]
    distances,near=cKDTree(uv).query(target,k=6)
    weights=1/(distances**2+.002**2);weights/=weights.sum(1,keepdims=True)
    transferred=(rgb[ids[near]]*weights[:,:,None]).sum(1).reshape(*xx.shape,3)
    low_frequency=gaussian_filter(transferred,sigma=(7,7,0),mode='nearest')
    median_color=np.median(rgb[ids],axis=0)
    material=median_color+(transferred-low_frequency)+(low_frequency-median_color)*.55
    colors=np.clip(material.reshape(-1,3)[inside],0,1)
    # A shallow sewn cloth base sits at the existing proxy underside (42 mm).
    z=.042+.0005*np.sin(20*xy[:,0])*np.sin(24*xy[:,1])
    positions=np.c_[xy,z]
    patch=np.zeros((len(positions),17),np.float32)
    patch[:,:3]=positions@r.T+o
    patch[:,6:9]=(colors-.5)/.28209479177387814
    patch[:,9]=6.0
    patch[:,10:13]=np.log([step*.82,step*.82,.00065])
    q=Rotation.from_matrix(r).as_quat();patch[:,13:17]=q[[3,0,1,2]]
    report={
        'source_points':len(raw),'source_records_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),
        'display_masked_source_points':int(mask.sum()),'synthetic_completion_points':len(patch),
        'source_points_deleted':0,'source_records_modified':0,'physical_parameters_changed':False,
        'foot_centers_xy_m':feet.tolist(),'bottom_z_m':.042,'donor_point_count':len(ids),
        'completion_method':'Inferred thin fabric base inside scan-fit bottom outline; six-neighbor side-cloth color transfer retaining local contrast and 55 percent of low-frequency variation; separate native Gaussian prim.',
        'status':'RECONSTRUCTED, NOT MEASURED SCAN DATA',
        'mask_rules':{'dark_neutral_below_m':.065,'low_remnants_below_m':.043,'foot_keep_radius_m':.010,'floor_streak_max_scale_m':.006,'replace_horizontal_underside_below_m':.064,
          'trailing_splats_center_below_m':.105,'trailing_splats_2_5_sigma_z_below_m':.033,'trailing_splats_foot_exclusion_m':.013,
          'purple_seam_below_m':.085,'purple_seam_red_minus_blue_below':.035},
        'restore':'Set /Hamper assetFinish=sourceOnly and /Hamper/ScanFrame/Gaussians scanAppearance=original; or open BeigeHamper_Original.usda.'}
    np.save(ROOT/'repair_display_mask.npy',mask)
    np.save(ROOT/'bottom_completion_points.npy',patch)
    np.save(ROOT/'bottom_color_donor_indices.npy',ids)
    (ROOT/'bottom_repair.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return raw,patch,mask,report

def author():
    raw,patch,mask,report=generate()
    stage=Usd.Stage.Open(str(ROOT/'BeigeHamper.usd'))
    root=stage.GetPrimAtPath('/Hamper')
    finish=root.GetVariantSets().AddVariantSet('assetFinish')
    finish.AddVariant('sourceOnly');finish.AddVariant('repaired');finish.SetVariantSelection('repaired')
    g=stage.GetPrimAtPath('/Hamper/ScanFrame/Gaussians')
    v=g.GetVariantSets().GetVariantSet('scanAppearance')
    v.AddVariant('repaired');v.SetVariantSelection('repaired')
    opacity=1/(1+np.exp(-raw[:,9]));opacity[mask]=0
    with v.GetVariantEditContext():g.GetAttribute('opacities').Set(Vt.FloatArray.FromNumpy(opacity))
    # The repair exists only inside its variant and is separate from all raw source records.
    with finish.GetVariantEditContext():
        repair=UsdVol.ParticleField3DGaussianSplat.Define(stage,'/Hamper/ScanFrame/BottomCompletion').GetPrim()
        def attr(name,kind,value):repair.CreateAttribute(name,kind).Set(value)
        attr('positions',Sdf.ValueTypeNames.Point3fArray,Vt.Vec3fArray.FromNumpy(patch[:,:3].copy()))
        attr('orientations',Sdf.ValueTypeNames.QuatfArray,Vt.QuatfArray.FromNumpy(patch[:,[14,15,16,13]].copy()))
        attr('scales',Sdf.ValueTypeNames.Float3Array,Vt.Vec3fArray.FromNumpy(np.exp(patch[:,10:13])))
        attr('opacities',Sdf.ValueTypeNames.FloatArray,Vt.FloatArray.FromNumpy(1/(1+np.exp(-patch[:,9]))))
        attr('radiance:sphericalHarmonicsDegree',Sdf.ValueTypeNames.Int,0)
        attr('radiance:sphericalHarmonicsCoefficients',Sdf.ValueTypeNames.Float3Array,Vt.Vec3fArray.FromNumpy(patch[:,6:9].copy()))
        repair.SetCustomDataByKey('provenance','USER-REQUESTED RECONSTRUCTION: inferred bottom surface with colors transferred from scanned side cloth; not original captured points.')
        repair.SetCustomDataByKey('pointCount',int(len(patch)))
        extent=np.array([patch[:,:3].min(0)-.01,patch[:,:3].max(0)+.01],np.float32)
        UsdGeom.Boundable(repair).CreateExtentAttr(Vt.Vec3fArray.FromNumpy(extent))
    root.SetCustomDataByKey('completionStatus','Original 40200 source records retained; inferred bottom in separate optional Gaussian prim.')
    stage.GetRootLayer().Save()
    original=Usd.Stage.Open(str(ROOT/'BeigeHamper_Original.usda'))
    original.OverridePrim('/Hamper').GetVariantSets().GetVariantSet('assetFinish').SetVariantSelection('sourceOnly')
    original.OverridePrim('/Hamper/ScanFrame/Gaussians').GetVariantSets().GetVariantSet('scanAppearance').SetVariantSelection('original')
    original.GetRootLayer().Save()
    return raw,patch,mask,report

if __name__=='__main__':
    raw,patch,mask,report=author();print(json.dumps(report,indent=2),flush=True)
    from render_cpu import render
    s=json.loads((ROOT/'selection.json').read_text());o=np.array(s['origin_source']);r=np.array(s['local_to_source_rotation'])
    clean=raw.copy();clean[mask,9]=-80;d=np.concatenate([clean,patch])
    views={'back_after':([-.68,.94,.58],[0,0,.30]),
           'front_after':([.68,-.94,.58],[0,0,.30]),
           'bottom_after':([.48,-.64,-.9],[0,0,.15]),
           'bottom_flat_after':([.02,-.03,-.95],[0,0,.08])}
    for name,(eye,target) in views.items():
        render(d,ROOT/f'qa/{name}.png',np.array(eye)@r.T+o,np.array(target)@r.T+o,size=(1100,1100),fov=40,background=(.95,.95,.95))
