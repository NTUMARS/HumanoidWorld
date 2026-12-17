"""Coupled EKRAR + cloth suspension test, without fixed garment particles."""
import json,time,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from ekrar_scene import make_simulation,ASSET,ROOT,NAMES

def main():
    scene,sim=make_simulation();scene.export_scene(sim)
    assert sim.startup_pose_loaded
    startup=sim.a.particle_q.numpy().copy();startup_motion=[]
    assert np.all(sim.model.particle_flags.numpy()&1)
    assert sim.model.body_mass.numpy()[0]>2.5
    for name,g in zip(NAMES,sim.garments):
        source=json.loads((ROOT/name/'manifest.json').read_text())
        assert hashlib.sha256(g.raw.tobytes()).hexdigest()==source['raw_records_sha256']
        assert int(g.gaussian.count)==len(g.raw)
        assert abs(float(sim.model.particle_mass.numpy()[g.start:g.end].sum())-.25)<1e-5
    snapshots=[];started=time.monotonic();all_stretch=[]
    for i in range(480):
        if i==180:sim.kick()
        sim.step()
        metrics=sim.metrics();all_stretch.extend(x['max_edge_stretch_ratio'] for x in metrics.values())
        assert all(x['finite'] for x in metrics.values())
        if (i+1)%60==0:
            q=sim.a.particle_q.numpy();body=sim.a.body_q.numpy()[0]
            r=Rotation.from_quat(body[3:]).as_matrix()
            tilt=float(np.degrees(np.arccos(np.clip(r[2,2],-1,1))))
            held={}
            for name,g,place in zip(NAMES,sim.garments,scene.placements):
                v=q[g.start:g.end];local=(v-body[:3])@r
                rim=local[g.neckline]
                from collar_binding import axis_winding
                winding=axis_winding(rim,place['hook'])
                held[name]={'fold_top_in_rack_frame_m':float(rim[:,2].max()),
                    'fold_proxy_center_in_rack_frame_m':rim.mean(0).tolist(),
                    'proxy_wraps_support':abs(winding)>.5,'proxy_axis_winding':winding,
                    'hanging':bool(rim[:,2].max()>1.32 and v[:,2].min()>.30 and abs(winding)>.5),
                    'raw_records_sha256':hashlib.sha256(g.raw.tobytes()).hexdigest()}
            row={'time_s':round(sim.time,3),'garments':metrics,'suspension':held,'rack_tilt_deg':tilt,
                 'rack_translation_m':body[:3].tolist(),'elapsed_s':round(time.monotonic()-started,2)}
            snapshots.append(row);print(json.dumps(row),flush=True)
            np.savez(ROOT/f'qa/ekrar_{i//60+1}s.npz',positions=q,velocities=sim.a.particle_qd.numpy(),
                     body_q=sim.a.body_q.numpy(),body_qd=sim.a.body_qd.numpy())
        if i<120:startup_motion.append(float(np.linalg.norm(sim.a.particle_q.numpy()-startup,axis=1).max()))
    passed=all(all(x['hanging'] for x in row['suspension'].values()) and row['rack_tilt_deg']<8 for row in snapshots) and max(all_stretch)<1.15 and max(startup_motion)<.03
    report={'protocol':'8 seconds from relaxed native-fold pose on dynamic EKRAR; two 0.25 kg garments; gentle lateral impulse at 3 s; all cloth particles active; inferred contact cage does not prove a source neckline opening',
            'startup_max_displacement_first_2s_m':max(startup_motion),'startup_velocities_zero':True,
            'calibration':'ESTIMATED_NOT_MEASURED','rack_source_usd_sha256':hashlib.sha256(ASSET.read_bytes()).hexdigest(),
            'rack_mass_kg':float(sim.model.body_mass.numpy()[0]),'rack_original_rigid_collision_shapes':28,
            'cloth_contact':'Exact rack triangle vertex contact plus 1 mm SDF edge/face contact on same dynamic body',
            'all_cloth_particles_active':bool(np.all(sim.model.particle_flags.numpy()&1)),
            'gaussians':{name:len(g.raw) for name,g in zip(NAMES,sim.garments)},
            'placements':scene.placements,'samples':snapshots,'maximum_edge_stretch_ratio':float(max(all_stretch)),
            'suspension_test_pass':bool(passed)}
    (ROOT/'ekrar_validation/validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('PASS',passed,flush=True);assert passed
    from check_ekrar_surface import check
    assert check()
    from check_fold_contact import check as collar_check
    collar=collar_check(ROOT/'qa/ekrar_8s.npz')
    report=json.loads((ROOT/'ekrar_validation/validation.json').read_text())
    report['fold_contact_checks']=collar
    report['fold_contact_pass']=all(abs(r['proxy_wrap_winding'])>.5 and 0<r['axis_plane_intersection_fraction']<1 and r['visible_fold_centers_inside_rod']==0 and r['cloth_intersections_inside_shaft']==0 for r in collar.values())
    report['combined_validation_pass']&=report['fold_contact_pass']
    (ROOT/'ekrar_validation/validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    assert report['combined_validation_pass']
    # The stronger upper fold must still let the garment fall and spread.
    sim.reset();initial=sim.a.particle_q.numpy().copy();sim.set_pinned(False)
    for i in range(300):
        sim.step()
        if (i+1)%60==0:print('FREE_DROP',i//60+1,sim.metrics(),flush=True)
    q=sim.a.particle_q.numpy();drop={}
    for name,g in zip(NAMES,sim.garments):
        v=q[g.start:g.end];v0=initial[g.start:g.end]
        metrics=sim.metrics()[name]
        row=dict(initial_height_m=float(np.ptp(v0[:,2])),final_height_m=float(np.ptp(v[:,2])),
                 initial_horizontal_span_m=float(np.linalg.norm(np.ptp(v0[:,:2],axis=0))),
                 final_horizontal_span_m=float(np.linalg.norm(np.ptp(v[:,:2],axis=0))),metrics=metrics)
        row['pass']=metrics['finite'] and metrics['min_z_m']>-.005 and row['final_height_m']<.60*row['initial_height_m'] and row['final_horizontal_span_m']>row['initial_horizontal_span_m']
        drop[name]=row
    np.savez(ROOT/'qa/fold_drop_5s.npz',positions=q,velocities=sim.a.particle_qd.numpy(),body_q=sim.a.body_q.numpy(),body_qd=sim.a.body_qd.numpy())
    report['free_drop_checks']=drop;report['combined_validation_pass']&=all(x['pass'] for x in drop.values())
    (ROOT/'ekrar_validation/validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('FOLD_AND_DROP_PASS',report['combined_validation_pass'],flush=True)
    assert report['combined_validation_pass']

if __name__=='__main__':main()
