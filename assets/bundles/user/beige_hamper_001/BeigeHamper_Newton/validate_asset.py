from runtime_setup import configure
configure()
from pathlib import Path
import json, hashlib, time
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
import newton, warp as wp, mujoco
from inspect_scan import ROOT, read_ply

def verify_data():
    s=Usd.Stage.Open(str(ROOT/'BeigeHamper.usd'))
    assert s and s.GetDefaultPrim().GetPath().pathString=='/Hamper'
    g=s.GetPrimAtPath('/Hamper/ScanFrame/Gaussians')
    ids=np.load(ROOT/'selected_source_indices.npy')
    _,_,original=read_ply(ROOT/'hamper_original.ply')
    raw=np.array(g.GetAttribute('source:rawFloat32Records').Get(),np.float32).reshape(-1,17)
    assert original.tobytes()==raw.tobytes()
    source_available=(ROOT/'source/output/ply-result/point_cloud/iteration_100/point_cloud.ply').exists()
    if source_available:
        _,names,scene=read_ply()
        assert scene[ids].tobytes()==raw.tobytes()
    assert np.array_equal(np.array(g.GetAttribute('positions').Get()),original[:,:3])
    assert np.array_equal(np.array(g.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get()),original[:,6:9])
    expected=json.loads((ROOT/'manifest.json').read_text())['original_record_sha256']
    assert hashlib.sha256(raw.tobytes()).hexdigest()==expected
    assert UsdGeom.GetStageMetersPerUnit(s)==1 and UsdGeom.GetStageUpAxis(s)=='Z'
    assert len(g.GetAttribute('positions').Get())==40200
    variants=g.GetVariantSets().GetVariantSet('scanAppearance')
    assert variants.GetVariantSelection()=='repaired'
    clean_opacity=np.array(g.GetAttribute('opacities').Get())
    mask=np.load(ROOT/'repair_display_mask.npy')|np.load(ROOT/'feet_display_mask.npy')
    assert np.all(clean_opacity[mask]==0) and int(mask.sum())==5935
    variants.SetVariantSelection('original')
    source_opacity=1/(1+np.exp(-original[:,9]))
    assert np.array_equal(np.array(g.GetAttribute('opacities').Get()),source_opacity)
    assert np.array_equal(clean_opacity[~mask],source_opacity[~mask])
    variants.SetVariantSelection('repaired')
    completion=s.GetPrimAtPath('/Hamper/ScanFrame/BottomCompletion')
    assert completion and len(completion.GetAttribute('positions').Get())==15002
    finish=s.GetDefaultPrim().GetVariantSets().GetVariantSet('assetFinish')
    finish.SetVariantSelection('sourceOnly')
    assert not s.GetPrimAtPath('/Hamper/ScanFrame/BottomCompletion')
    finish.SetVariantSelection('repaired')
    cfg=json.loads((ROOT/'physics_config.json').read_text())
    builder=newton.ModelBuilder(up_axis=newton.Axis.Z,gravity=(0,0,-cfg['gravity_m_s2']))
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_usd(str(ROOT/'BeigeHamper.usd'),floating=True,enable_self_collisions=False,
                    xform=wp.transform(wp.vec3(0,0,.10),wp.quat_identity()))
    assert builder.body_count==1
    gaussians=[v for v in builder.shape_source if isinstance(v,newton.Gaussian)]
    assert len(gaussians)==3 and sorted(v.count for v in gaussians)==[15002,20256,40200]
    report={'raw_record_bitwise_equal':True,'compared_to_full_source_scene':source_available,'raw_sha256':hashlib.sha256(raw.tobytes()).hexdigest(),
            'usd_native_source_gaussian_count':len(ids),'newton_imported_source_gaussian_count':40200,
            'newton_imported_completion_gaussian_count':35258,'newton_imported_total_gaussian_count':75458,
            'completion_separate_and_reversible':True,
            'newton_version':newton.__version__,'usd_version':list(Usd.GetVersion()),
            'rigid_bodies':builder.body_count,'imported_mass_kg':float(builder.body_mass[0]),
            'asset_shapes':builder.shape_count,'calibrated_physics':False,
            'reversible_display_mask_verified':True,'display_masked_points':int(mask.sum())}
    assert abs(builder.body_mass[0]-cfg['mass_kg'])<1e-5
    return builder,report

def run():
    start=time.monotonic();builder,report=verify_data()
    cfg=builder.default_shape_cfg.copy();cfg.mu=.5;cfg.restitution=0.;cfg.margin=0.;cfg.gap=0.
    cfg.ke=62500.;cfg.kd=500.
    cfg.density=0
    builder.add_ground_plane(cfg=cfg,label='ground')
    ball=builder.add_body(xform=wp.transform(wp.vec3(0,0,.95),wp.quat_identity()),mass=.05,label='opening_probe')
    ball_cfg=cfg.copy();ball_cfg.density=0
    builder.add_shape_sphere(ball,radius=.035,cfg=ball_cfg,label='opening_probe_sphere')
    # Set finite sphere inertia explicitly since the shape density is zero.
    builder.body_inertia[ball]=wp.mat33(np.eye(3,dtype=np.float32)*(.4*.05*.035**2))
    model=builder.finalize(device='cpu')
    solver=newton.solvers.SolverMuJoCo(model,use_mujoco_cpu=True,iterations=100,cone='elliptic',
                                    nconmax=4096,njmax=16384,enable_multiccd=True,update_data_interval=0)
    # Installed Newton/MuJoCo combination culls valid contacts with this compound
    # body's inertial-frame BVH. Use exact geometry checks, verified by the drop test.
    solver.mj_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
    states=[model.state(),model.state()];control=model.control()
    dt=1/1200;duration=4.;samples=[];maximum_penetration=0.;min_bottom=1.;peak_contact_count=0
    for step in range(int(duration/dt)):
        states[0].clear_forces();solver.step(states[0],states[1],control,None,dt);states.reverse()
        pose=states[0].body_q.numpy()
        assert np.isfinite(pose).all()
        min_bottom=min(min_bottom,float(pose[0,2]))
        peak_contact_count=max(peak_contact_count,int(solver.mj_data.ncon))
        if solver.mj_data.ncon:
            maximum_penetration=max(maximum_penetration,max(0.,-float(np.min(solver.mj_data.contact.dist[:solver.mj_data.ncon]))))
        if step%60==0:samples.append({'t':round((step+1)*dt,5),'hamper_pose':pose[0].tolist(),'sphere_pose':pose[ball].tolist()})
    final=states[0].body_q.numpy()
    local_ball=wp.transform_point(wp.transform_inverse(wp.transform(*[wp.vec3(*final[0,:3]),wp.quat(*final[0,3:])])),wp.vec3(*final[ball,:3]))
    report.update({'test':'4 seconds: hamper 10 cm drop, 7 cm diameter sphere falling through open top',
                   'step_hz':1200,'peak_contact_count':peak_contact_count,'maximum_contact_penetration_m':maximum_penetration,
                   'solver_workaround':'MuJoCo midphase disabled: otherwise this installed build culls valid compound-body contacts',
                   'minimum_body_origin_z_m':min_bottom,'final_hamper_pose':final[0].tolist(),
                   'final_sphere_in_hamper_coordinates_m':list(local_ball),'elapsed_s':time.monotonic()-start,
                   'finite_state':True,'samples':samples})
    report['drop_settled']=abs(float(final[0,2]))<.015
    report['opening_and_base_pass']=abs(float(local_ball[0]))<.14 and abs(float(local_ball[1]))<.10 and .05<float(local_ball[2])<.15
    report['contact_penetration_below_5mm']=maximum_penetration<.005
    (ROOT/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2),flush=True)
    assert report['drop_settled'] and report['opening_and_base_pass'] and report['contact_penetration_below_5mm']

if __name__=='__main__':run()
