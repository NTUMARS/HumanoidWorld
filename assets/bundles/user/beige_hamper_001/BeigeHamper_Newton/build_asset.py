"""Author portable OpenUSD with raw records, Gaussian visuals and hollow rigid collision."""
from runtime_setup import configure
configure()
from pathlib import Path
import hashlib, json
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdVol, UsdPhysics, UsdShade, Sdf, Vt, Gf
from inspect_scan import ROOT, QA, read_ply

def attribute(prim,name,typ,value,custom=False):
    prim.CreateAttribute(name,typ,custom=custom).Set(value)

def write_mesh(stage,path,mesh):
    m=UsdGeom.Mesh.Define(stage,path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.float32(mesh.vertices)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(mesh.faces),3,np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.int32(mesh.faces.ravel())))
    m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
    m.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.float32(mesh.bounds)))
    return m

def make_hull(v):
    h=ConvexHull(v)
    m=trimesh.Trimesh(vertices=v,faces=h.simplices,process=True)
    m.fix_normals()
    return m

def collision_parts(p,raw,cfg):
    rgb=np.clip(.5+.28209479177387814*raw[:,6:9],0,1)
    strong=(raw[:,9]>.4)&(rgb[:,0]>.4)&(rgb[:,0]>rgb[:,2]*1.04)
    theta=np.arctan2(p[:,1],p[:,0]);rad=np.linalg.norm(p[:,:2],axis=1)
    angles=np.linspace(-np.pi,np.pi,48,endpoint=False)
    z_levels=np.array([.046,.10,.20,.32,.43,.52,.583])
    radii=[]
    for z in z_levels:
        rr=[]
        for t in angles:
            da=np.abs(np.arctan2(np.sin(theta-t),np.cos(theta-t)))
            sel=strong&(np.abs(p[:,2]-z)<(.022 if z>.55 else .035))&(da<.10)&(rad>.06)
            # Median avoids pushing the cloth wall out to a separate hanging strap.
            rr.append(np.median(rad[sel]) if np.sum(sel)>=3 else np.nan)
        rr=np.array(rr);valid=np.isfinite(rr)
        rr=np.interp(np.arange(len(rr)),np.flatnonzero(valid),rr[valid],period=len(rr))
        radii.append(median_filter(rr,size=3,mode='wrap'))
    radii=np.array(radii)
    rings=np.stack([np.cos(angles)[None]*radii,np.sin(angles)[None]*radii,np.tile(z_levels[:,None],(1,len(angles)))],axis=-1)
    inner=rings.copy();th=cfg['shell_collision_thickness_m']
    inner[:,:,:2]*=(1-th/radii)[:,:,None]
    parts=[]
    for j in range(len(z_levels)-1):
        for i in range(len(angles)):
            k=(i+1)%len(angles)
            v=np.array([rings[j,i],rings[j,k],rings[j+1,i],rings[j+1,k],inner[j,i],inner[j,k],inner[j+1,i],inner[j+1,k]])
            parts.append((f'wall_{j:02}_{i:02}',make_hull(v)))
    # Closed base below the open interior; no convex hull spans the whole basket.
    base=np.vstack([rings[0],rings[0]-[0,0,th]])
    parts.append(('base',make_hull(base)))
    # Two support frames measured from the end-side scan; approximate thin tubes.
    # The fabric and both frames are attached to the same requested rigid body.
    rad_frame=cfg['frame_radius_m']
    for sign in [-1,1]:
        x=sign*.212
        nodes=[[x,-.103,.006],[x,-.103,.552]]
        for t in np.linspace(np.pi,np.pi/2,6)[1:]:nodes.append([x,-.062+.041*np.cos(t),.552+.041*np.sin(t)])
        nodes.append([x,.062,.593])
        for t in np.linspace(np.pi/2,0,6)[1:]:nodes.append([x,.062+.041*np.cos(t),.552+.041*np.sin(t)])
        nodes.append([x,.103,.006])
        for i,(a,b) in enumerate(zip(nodes,nodes[1:])):
            a=np.array(a);b=np.array(b);length=np.linalg.norm(b-a)
            m=trimesh.creation.capsule(radius=rad_frame,height=length,count=[6,8])
            transform=trimesh.geometry.align_vectors([0,0,1],(b-a)/length)
            transform[:3,3]=(a+b)/2
            m.apply_transform(transform)
            m=m.convex_hull
            m.metadata['capsule']={'radius':rad_frame,'height':length,'center':((a+b)/2).tolist(),'rotation':transform[:3,:3].tolist()}
            parts.append((f'frame_{sign+1}_{i:02}',m))
    return parts,{'angles':angles.tolist(),'z_levels':z_levels.tolist(),'radii':radii.tolist(),
                  'method':'48 angular median profiles, 7 measured height bands; thin convex wall panels, bottom, approximate support frame tubes',
                  'caveats':'Hidden surfaces and material thickness are approximate; textile straps are visual-only; frame tube fit is approximate'}

def main():
    ids=np.load(ROOT/'selected_source_indices.npy')
    source_path=ROOT/'source/output/ply-result/point_cloud/iteration_100/point_cloud.ply'
    if source_path.exists():
        header,names,scene=read_ply();d=np.array(scene[ids])
        source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest()
    else:
        header,names,d=read_ply(ROOT/'hamper_original.ply');d=np.array(d)
        source_sha256=json.loads((ROOT/'manifest.json').read_text())['source_scene_sha256']
    selection=json.loads((ROOT/'selection.json').read_text());cfg=json.loads((ROOT/'physics_config.json').read_text())
    origin=np.array(selection['origin_source']);r=np.array(selection['local_to_source_rotation'])
    p=(d[:,:3].astype(float)-origin)@r
    parts,collision_meta=collision_parts(p,d,cfg)
    combined=trimesh.util.concatenate([m for _,m in parts]);combined.export(ROOT/'collision_proxy.ply')
    (ROOT/'collision_fit.json').write_text(json.dumps(collision_meta,indent=2))
    # Inertia of hollow proxy, scaled to the explicit assumed total mass.
    volumes=np.array([abs(m.volume) for _,m in parts]);masses=cfg['mass_kg']*volumes/volumes.sum()
    centers=np.array([m.center_mass for _,m in parts]);com=(centers*masses[:,None]).sum(0)/masses.sum()
    inertia=np.zeros((3,3))
    for (_,m),mass,c in zip(parts,masses,centers):
        delta=c-com
        inertia+=m.moment_inertia*(mass/abs(m.volume))+mass*(np.dot(delta,delta)*np.eye(3)-np.outer(delta,delta))
    values,vectors=np.linalg.eigh(inertia)
    if np.linalg.det(vectors)<0:vectors[:,0]*=-1
    axes=Rotation.from_matrix(vectors).as_quat()
    stage=Usd.Stage.CreateNew(str(ROOT/'BeigeHamper.usd'))
    UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdPhysics.SetStageKilogramsPerUnit(stage,1.)
    root=UsdGeom.Xform.Define(stage,'/Hamper').GetPrim();stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    mass=UsdPhysics.MassAPI.Apply(root);mass.CreateMassAttr(cfg['mass_kg']);mass.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*values));mass.CreatePrincipalAxesAttr(Gf.Quatf(float(axes[3]),Gf.Vec3f(*axes[:3])))
    root.SetCustomDataByKey('physicsCalibration','UNMEASURED: assumed mass/friction; scan-fit rigid geometry')
    root.SetCustomDataByKey('source','Desktop/assets/clothes_box.zip: toy3')
    root.SetCustomDataByKey('pointCount',int(len(ids)))
    root.SetCustomDataByKey('rawPointRecordsSHA256',hashlib.sha256(d.tobytes()).hexdigest())
    # Coordinate changes are authored on an Xform, preserving source float positions.
    frame=UsdGeom.Xform.Define(stage,'/Hamper/ScanFrame')
    matrix=np.eye(4);matrix[:3,:3]=r;matrix[3,:3]=-origin@r
    frame.AddTransformOp().Set(Gf.Matrix4d(matrix.tolist()))
    g=UsdVol.ParticleField3DGaussianSplat.Define(stage,'/Hamper/ScanFrame/Gaussians').GetPrim()
    attribute(g,'positions',Sdf.ValueTypeNames.Point3fArray,Vt.Vec3fArray.FromNumpy(d[:,:3].copy()))
    q=d[:,[14,15,16,13]].copy();q/=np.linalg.norm(q,axis=1,keepdims=True)
    attribute(g,'orientations',Sdf.ValueTypeNames.QuatfArray,Vt.QuatfArray.FromNumpy(q))
    scales=np.exp(d[:,10:13]);opacity=1/(1+np.exp(-d[:,9]))
    attribute(g,'scales',Sdf.ValueTypeNames.Float3Array,Vt.Vec3fArray.FromNumpy(scales))
    attribute(g,'opacities',Sdf.ValueTypeNames.FloatArray,Vt.FloatArray.FromNumpy(opacity))
    attribute(g,'radiance:sphericalHarmonicsDegree',Sdf.ValueTypeNames.Int,0)
    attribute(g,'radiance:sphericalHarmonicsCoefficients',Sdf.ValueTypeNames.Float3Array,Vt.Vec3fArray.FromNumpy(d[:,6:9].copy()))
    attribute(g,'projectionModeHint',Sdf.ValueTypeNames.Token,'perspective')
    attribute(g,'sortingModeHint',Sdf.ValueTypeNames.Token,'zDepth')
    attribute(g,'source:indices',Sdf.ValueTypeNames.Int64Array,Vt.Int64Array.FromNumpy(ids.astype(np.int64)),True)
    attribute(g,'source:fieldNames',Sdf.ValueTypeNames.StringArray,names,True)
    attribute(g,'source:rawFloat32Records',Sdf.ValueTypeNames.FloatArray,Vt.FloatArray.FromNumpy(d.ravel()),True)
    maxscale=scales.max(axis=1)*4
    extent=np.array([(d[:,:3]-maxscale[:,None]).min(0),(d[:,:3]+maxscale[:,None]).max(0)],np.float32)
    UsdGeom.Boundable(g).CreateExtentAttr(Vt.Vec3fArray.FromNumpy(extent))
    mat=UsdShade.Material.Define(stage,'/Hamper/PhysicsMaterial')
    pm=UsdPhysics.MaterialAPI.Apply(mat.GetPrim());pm.CreateStaticFrictionAttr(cfg['static_friction']);pm.CreateDynamicFrictionAttr(cfg['dynamic_friction']);pm.CreateRestitutionAttr(cfg['restitution'])
    for name,m in parts:
        if 'capsule' in m.metadata:
            cp=m.metadata['capsule'];mesh=UsdGeom.Capsule.Define(stage,'/Hamper/Collision/'+name)
            mesh.CreateRadiusAttr(cp['radius']);mesh.CreateHeightAttr(cp['height']);mesh.CreateAxisAttr('Z')
            xf=UsdGeom.Xformable(mesh);xf.AddTranslateOp().Set(Gf.Vec3d(*cp['center']))
            cq=Rotation.from_matrix(cp['rotation']).as_quat()
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(cq[3]),Gf.Vec3d(*cq[:3])))
            prim=mesh.GetPrim()
        else:
            mesh=write_mesh(stage,'/Hamper/Collision/'+name,m);prim=mesh.GetPrim()
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
        mesh.CreateVisibilityAttr('invisible')
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,materialPurpose='physics')
        prim.AddAppliedSchema('NewtonCollisionAPI')
        attribute(prim,'newton:contactMargin',Sdf.ValueTypeNames.Float,cfg['contact_margin_m'])
        attribute(prim,'newton:contactGap',Sdf.ValueTypeNames.Float,cfg['contact_gap_m'])
        attribute(prim,'newton:contact_ke',Sdf.ValueTypeNames.Float,cfg['contact_stiffness'])
        attribute(prim,'newton:contact_kd',Sdf.ValueTypeNames.Float,cfg['contact_damping'])
        prim.AddAppliedSchema('MjcGeomAPI')
        attribute(prim,'mjc:solref',Sdf.ValueTypeNames.Float2,Gf.Vec2f(*cfg['mujoco_solref']))
    stage.GetRootLayer().Save()
    from shadow_correction import apply_correction
    display_correction=apply_correction()
    completion=None
    if (ROOT/'bottom_repair.json').exists():
        from repair_bottom import author
        completion=author()[3]
    if (ROOT/'feet_repair.json').exists():
        from repair_feet import author as author_feet
        author_feet()
    manifest={'source_scene_sha256':source_sha256,
              'original_record_sha256':hashlib.sha256(d.tobytes()).hexdigest(),'point_count':len(ids),'fields':names,
              'sh_degree':0,'source_has_higher_order_sh':False,'collision_shapes':len(parts),
              'display_correction':display_correction,
              'bottom_completion':completion,
              'visual_bounds_local_m':[p.min(0).tolist(),p.max(0).tolist()],
              'collision_bounds_local_m':combined.bounds.tolist(),'center_of_mass_m':com.tolist(),'inertia_kg_m2':inertia.tolist(),
              'diagonal_inertia_kg_m2':values.tolist(),'physical_parameters':cfg,
              'limitations':['Segmentation boundaries are conservative, not semantic ground truth.',
              'Scan holes, floaters and source limitations are preserved; unseen surfaces cannot be recovered.',
              'Source exports SH degree 0 only; no missing higher order coefficients invented.',
              'This BeigeHamper.usd is the all-rigid reference; BeigeHamper_Deformable.usd is the current flexible version.',
              'Mass, friction, collision thickness and mass distribution are uncalibrated.',
              'Collision shell is a fitted proxy, separate from exact source Gaussian records.']}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print(json.dumps({k:manifest[k] for k in ['point_count','collision_shapes','visual_bounds_local_m','collision_bounds_local_m','center_of_mass_m','diagonal_inertia_kg_m2']},indent=2))

if __name__=='__main__':main()
