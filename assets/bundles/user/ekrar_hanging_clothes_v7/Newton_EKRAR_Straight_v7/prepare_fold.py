"""Relax the stronger native fold from the previous collision-checked placement."""
import json,time
import numpy as np
from ekrar_scene import make_simulation,pose_signature,ROOT

def main():
    scene,sim=make_simulation(settled=False,config_override={'air_drag_rate_per_s':20.})
    old=np.load(ROOT/'ekrar_validation/fold_preparation_seed.npz')
    sim.initial=old['positions'].copy();sim.initial_body=old['body_q'].copy();sim.reset()
    assert np.all(sim.model.particle_flags.numpy()&1)
    rows=[];started=time.monotonic()
    for i in range(120):
        sim.step()
        if (i+1)%60==0:
            row=dict(time_s=sim.time,metrics=sim.metrics(),elapsed_s=time.monotonic()-started)
            rows.append(row);print('FOLD_RELAX',json.dumps(row),flush=True)
            assert all(m['finite'] and m['min_z_m']>.30 and m['max_edge_stretch_ratio']<1.15 for m in row['metrics'].values())
    np.savez(ROOT/'ekrar_validation/settled_start.npz',positions=sim.a.particle_q.numpy(),body_q=sim.a.body_q.numpy(),signature=pose_signature(sim,scene))
    scene,sim=make_simulation()
    for i in range(120):
        sim.step()
        if (i+1)%60==0:print('RUNTIME_RELAX',i//60+1,sim.metrics(),flush=True)
    np.savez(ROOT/'ekrar_validation/settled_start.npz',positions=sim.a.particle_q.numpy(),body_q=sim.a.body_q.numpy(),signature=pose_signature(sim,scene))
    report=dict(protocol='Start from collision-checked prior placement; 2 s at 20/s air damping, then 2 s at runtime 5/s damping. All particles active throughout. Delivered initial velocities are zero.',samples=rows,final_metrics=sim.metrics(),top_bending_multiplier=sim.cfg['top_bending_multiplier'])
    (ROOT/'ekrar_validation/relaxation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    scene.export_scene(sim);print('NATIVE_FOLD_PREPARED',flush=True)

if __name__=='__main__':main()
