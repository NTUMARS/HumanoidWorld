"""Continue the 8-second post-push state to resolve delayed-slip concerns."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from ekrar_scene import make_simulation,ROOT,NAMES
from collar_binding import axis_winding
from check_fold_contact import check

def main():
    scene,sim=make_simulation();previous=np.load(ROOT/'qa/ekrar_8s.npz')
    sim.initial=previous['positions'].copy();sim.initial_body=previous['body_q'].copy();sim.reset()
    sim.a.particle_qd.assign(previous['velocities']);sim.a.body_qd.assign(previous['body_qd'])
    samples=[];all_pass=True
    for frame in range(480):
        sim.step()
        if (frame+1)%60==0:
            body=sim.a.body_q.numpy()[0];r=Rotation.from_quat(body[3:]);q=sim.a.particle_q.numpy()
            metrics=sim.metrics();row=dict(total_time_s=8+sim.time,garments=metrics,support={})
            tilt=float(np.degrees(np.arccos(np.clip(r.as_matrix()[2,2],-1,1))))
            row['rack_tilt_deg']=tilt;all_pass&=tilt<8
            for name,g,hook in zip(NAMES,sim.garments,scene.hooks):
                local=r.inv().apply(q[g.start:g.end]-body[:3]);rim=local[g.neckline]
                winding=axis_winding(rim,hook)
                held=bool(abs(winding)>.5 and rim[:,2].max()>1.32 and metrics[name]['min_z_m']>.30 and metrics[name]['finite'] and metrics[name]['max_edge_stretch_ratio']<1.15)
                row['support'][name]=dict(held=held,proxy_winding=float(winding),proxy_center_m=rim.mean(0).tolist())
                all_pass&=held
            samples.append(row);print('EXTENDED_HANG',json.dumps(row),flush=True)
    path=ROOT/'qa/fold_hang_16s.npz'
    np.savez(path,positions=sim.a.particle_q.numpy(),velocities=sim.a.particle_qd.numpy(),body_q=sim.a.body_q.numpy(),body_qd=sim.a.body_qd.numpy())
    contact=check(path)
    all_pass&=all(v['visible_fold_centers_inside_rod']==0 and v['cloth_intersections_inside_shaft']==0 and v['physical_samples_over_3mm_inside']==0 for v in contact.values())
    report_path=ROOT/'ekrar_validation/validation.json';report=json.loads(report_path.read_text())
    report['extended_hang_check']=dict(protocol='Continue the post-push 8 s state for another 8 s. Rebuild solver contacts; retain saved velocities; all particles dynamic.',samples=samples,final_contact=contact,passed=bool(all_pass))
    report['combined_validation_pass']&=bool(all_pass)
    report_path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print('EXTENDED_HANG_PASS',all_pass,flush=True);assert all_pass

if __name__=='__main__':main()
