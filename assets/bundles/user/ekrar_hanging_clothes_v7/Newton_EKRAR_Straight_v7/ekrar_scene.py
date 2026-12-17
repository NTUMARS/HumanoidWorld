"""Actual EKRAR geometry, with two scanned garments on its 1.35 m branches."""
import json,hashlib
import os
os.environ['PXR_WORK_THREAD_LIMIT']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,Gf,Sdf,Vt
import newton
from newton_clothes import ROOT,NAMES,RUNTIME,Garment,ClothesSimulation

ASSET=ROOT/'ekrar_validation/ekrar_coat_stand_newton/assets/EKRAR_Official_PBR_Newton.usdc'

class EkrarScene:
    def __init__(self):
        self.stage=Usd.Stage.Open(ASSET.as_posix())
        mesh=UsdGeom.Mesh(self.stage.GetPrimAtPath('/EKRAR/Visual/OfficialMesh'))
        self.vertices=np.asarray(mesh.GetPointsAttr().Get(),np.float32)
        self.faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),np.int32).reshape(-1,3)
        self.uv=np.asarray(UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st').Get(),np.float32)
        parts=trimesh.Trimesh(self.vertices,self.faces,process=True).split(only_watertight=False)
        hooks=[]
        for part in parts:
            if part.bounds[0,2]>1.33 and part.bounds[1,2]<1.37 and len(part.vertices)>60 and abs(part.centroid[0])>.03:
                v=np.asarray(part.vertices);center=v.mean(0);axis=np.linalg.svd(v-center)[2][0]
                if axis[2]<0:axis=-axis
                axial=(v-center)@axis
                hooks.append(dict(center=center.tolist(),axis=axis.tolist(),
                    start=(center+axial.min()*axis).tolist(),end=(center+axial.max()*axis).tolist(),
                    radius_m=float(np.quantile(np.linalg.norm(v-center-axial[:,None]*axis,axis=1),.9))))
        self.hooks=sorted(hooks,key=lambda h:h['center'][0])
        assert len(self.hooks)==2
        self.placements=[]

    def make_garments(self,override=None):
        garments=[]
        for name,hook in zip(NAMES,self.hooks):
            yaw=float(np.arctan2(hook['axis'][1],hook['axis'][0])+np.pi/2)
            # Contact cage supports the existing gathered fold; it is not a recovered neckline.
            tilt=0.
            rotation=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('x',tilt).as_matrix()
            stage=Usd.Stage.Open((ROOT/name/(name+'.usd')).as_posix())
            local=np.array(stage.GetDefaultPrim().GetAttribute('cloth:branchCenter').Get())
            fraction=.22 if name=='BlackLinen' else .40
            target=np.array(hook['start'])*(1-fraction)+np.array(hook['end'])*fraction
            offset=target-rotation@local
            garment=Garment(ROOT/name/(name+'.usd'),offset,override,yaw=yaw,tilt=tilt)
            if garment.fold_binding is not None:garment.fold_binding.hook=hook
            garments.append(garment)
            self.placements.append(dict(name=name,yaw_rad=yaw,tilt_rad=tilt,rotation_xyzw=Rotation.from_matrix(rotation).as_quat().tolist(),offset_m=offset.tolist(),target_m=target.tolist(),hook=hook))
        return garments

    def add_to_builder(self,builder,ground):
        # Original 28 convex/sole shapes handle stand-ground rigid contact. Their broad
        # horizontal bands bridge empty space beside hooks, so cloth contact uses the
        # actual 6,503-triangle visible geometry instead, on the same moving rigid body.
        start=len(builder.shape_flags)
        builder.add_usd(ASSET.as_posix(),floating=True,load_visual_shapes=False,
                        hide_collision_shapes=True,enable_self_collisions=False)
        self.body_index=len(builder.body_q)-1
        for index in range(start,len(builder.shape_flags)):
            builder.shape_flags[index]&=~int(newton.ShapeFlags.COLLIDE_PARTICLES)
        cfg=ground.copy();cfg.mu=.65;cfg.has_shape_collision=True;cfg.has_particle_collision=True
        # This is a second contact representation of the existing rack, not
        # additional material. Preserve the source body's mass and inertia.
        cfg.density=0.
        contact_mesh=newton.Mesh(self.vertices,self.faces.ravel())
        contact_mesh.build_sdf(target_voxel_size=.001,margin=.02,narrow_band_range=(-.015,.015),
                               sign_method='normal',cache_dir=RUNTIME/'ekrar_sdf')
        self.cloth_shape=builder.add_shape_mesh(self.body_index,
            mesh=contact_mesh,cfg=cfg,label='EKRAR_ExactClothContact')
        # Newton provisions a prebuilt mesh SDF on a shape-collision-enabled shape.
        # Filter the ground pair so only the source sole/convex shapes carry the stand.
        builder.add_shape_collision_filter_pair(0,self.cloth_shape)
        return [self.cloth_shape]

    def export_scene(self,sim=None):
        stage=Usd.Stage.CreateNew((ROOT/'EKRAR_Hanging_Clothes.usd').as_posix())
        UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
        root=UsdGeom.Xform.Define(stage,'/World').GetPrim();stage.SetDefaultPrim(root)
        root.SetCustomDataByKey('description','Two scanned linen garments, original scale, on actual EKRAR middle-upper hooks; use run_ekrar.py for Newton cloth simulation')
        rack=stage.DefinePrim('/World/EKRAR','Xform')
        rack.GetReferences().AddReference(ASSET.relative_to(ROOT).as_posix())
        if sim is not None:
            pose=sim.a.body_q.numpy()[0];xf=UsdGeom.Xformable(rack)
            xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(*pose[:3].astype(float)))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(pose[6]),Gf.Vec3d(*pose[3:6].astype(float))))
        for placement in self.placements:
            name=placement['name'];p=stage.DefinePrim('/World/'+name,'Xform')
            p.GetReferences().AddReference(name+'/'+name+'.usd')
            xf=UsdGeom.Xformable(p)
            xf.AddTranslateOp().Set(Gf.Vec3d(*placement['offset_m']))
            xyzw=placement['rotation_xyzw']
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(xyzw[3],Gf.Vec3d(*xyzw[:3])))
            if sim is not None:
                g=next(g for g in sim.garments if np.allclose(g.offset,placement['offset_m']))
                v=sim.a.particle_q.numpy()[g.start:g.end];centers,cov=g.deform(v)
                local=(centers-g.offset)@g.rotation+g.origin
                local_cov=g.rotation.T@cov@g.rotation
                values,vectors=np.linalg.eigh(local_cov)
                vectors[np.linalg.det(vectors)<0,:,0]*=-1
                quats=Rotation.from_matrix(vectors).as_quat().astype(np.float32)
                scales=np.sqrt(np.maximum(values,1e-14)).astype(np.float32)
                gp=stage.GetPrimAtPath('/World/'+name+'/ScanFrame/Gaussians')
                gp.GetAttribute('positions').Set(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
                gp.GetAttribute('scales').Set(Vt.Vec3fArray.FromNumpy(scales))
                gp.GetAttribute('orientations').Set(Vt.QuatfArray.FromNumpy(quats))
                extent=np.array([(local-scales.max(1)[:,None]*4).min(0),(local+scales.max(1)[:,None]*4).max(0)],np.float32)
                gp.GetAttribute('extent').Set(Vt.Vec3fArray.FromNumpy(extent))
                mp=UsdGeom.Mesh(stage.GetPrimAtPath('/World/'+name+'/SimulationMesh'))
                lv=((v-g.offset)@g.rotation).astype(np.float32)
                mp.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(lv))
                mp.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([lv.min(0),lv.max(0)])))
                if g.collar_binding is not None:
                    from collar_binding import collar_backing
                    layers,color=collar_backing(g)
                    for k,(faces,opacity) in enumerate(layers):
                        surface=UsdGeom.Mesh.Define(stage,'/World/'+name+'/InferredCollarSurface/Layer'+str(k))
                        surface.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(lv))
                        surface.CreateFaceVertexCountsAttr([3]*len(faces))
                        surface.CreateFaceVertexIndicesAttr(faces.flatten().tolist())
                        surface.CreateDoubleSidedAttr(True)
                        surface.CreateSubdivisionSchemeAttr('none')
                        surface.CreateDisplayColorAttr([Gf.Vec3f(*color.astype(float))])
                        surface.CreateDisplayOpacityAttr([opacity])
                        surface.GetPrim().SetCustomDataByKey('description','Inferred visual coverage reusing the physical upper fabric; no cap, extra strap, additional physical faces, or synthetic Gaussian records.')
        root.CreateAttribute('cloth:pose',Sdf.ValueTypeNames.String).Set('gravity_relaxed_native_fold' if sim is not None else 'preparation')
        # Match the loader's precise cloth-only collision shape. Keep original rigid
        # colliders for stand-ground contact and record the runtime distinction.
        p=stage.GetPrimAtPath('/World/EKRAR/Visual/OfficialMesh')
        p.CreateAttribute('cloth:contactUsesExactVisualTriangles',Sdf.ValueTypeNames.Bool).Set(True)
        root.CreateAttribute('cloth:runtimeLoader',Sdf.ValueTypeNames.String).Set('run_ekrar.py / ekrar_scene.py')
        stage.GetRootLayer().Save()
        (ROOT/'ekrar_validation/placements.json').write_text(json.dumps(self.placements,indent=2),encoding='utf8')

def pose_signature(sim,scene):
    h=hashlib.sha256()
    h.update(b'ekrar_contact_density_zero_v1')
    for g in sim.garments:h.update(g.v.tobytes());h.update(g.f.tobytes());h.update(g.bending_reference.tobytes())
    h.update(json.dumps(scene.placements,sort_keys=True).encode())
    # Preparation may use additional air damping; constitutive parameters must match.
    cfg={k:v for k,v in sim.cfg.items() if k!='air_drag_rate_per_s'}
    h.update(json.dumps(cfg,sort_keys=True).encode())
    return h.hexdigest()

def make_simulation(device='cuda:0',settled=True,config_override=None):
    scene=EkrarScene();sim=ClothesSimulation(device=device,scene=scene,config_override=config_override)
    for g in sim.garments:
        if g.fold_binding is not None:
            g.fold_binding.contact_provider=lambda:(sim.a.body_q.numpy()[0],sim.pinned)
    sim.startup_pose_loaded=False
    cache=ROOT/'ekrar_validation/settled_start.npz'
    if settled and cache.exists():
        data=np.load(cache)
        if str(data['signature'])!=pose_signature(sim,scene):
            raise RuntimeError('Settled fold pose is stale. Run prepare_fold.py.')
        sim.initial=data['positions'].copy();sim.initial_body=data['body_q'].copy()
        sim.startup_pose_loaded=True
    else:
        # Collision-free preparation: the rim stays horizontal while the lower fabric
        # bends outward, clear of the stand's legs. This transient is never the saved startup.
        q=sim.initial.copy()
        for g in sim.garments:
            if g.cfg.get('neckline_rest_formed'):continue
            if g.cfg.get('neckline_local_surface_binding'):
                from collar_binding import threaded_pose
                q[g.start:g.end]=threaded_pose(g)
                continue
            relative=(g.v-g.branch_center)@g.rotation
            depth=relative[:,2].max()-relative[:,2]
            t=np.clip((depth-.04)/.16,0,1);angle=-.36*t*t*(3-2*t)
            y=relative[:,1].copy();z=relative[:,2].copy()
            relative[:,1]=np.cos(angle)*y-np.sin(angle)*z
            relative[:,2]=np.sin(angle)*y+np.cos(angle)*z
            q[g.start:g.end]=relative@g.rotation.T+g.branch_center
        sim.initial=q
    sim.reset()
    return scene,sim

if __name__=='__main__':
    scene,sim=make_simulation();scene.export_scene(sim)
    print('EKRAR_BUILT',sim.model.body_count,sim.model.shape_count,scene.placements,flush=True)
    for i in range(60):sim.step()
    print('ONE_SECOND',sim.metrics(),sim.a.body_q.numpy(),flush=True)
