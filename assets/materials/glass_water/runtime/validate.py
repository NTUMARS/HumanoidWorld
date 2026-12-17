"""Behavioral qualification: containment, pour, stop with water left, restart."""
from runtime import OUTPUT
import importlib.metadata as metadata
import json
import time
import numpy as np
import warp as wp
from simulation import PourScene

def main():
    scene=PourScene();samples=[];timings=[]
    stages=[('rest',0,2.),('pour',110,2.5),('return',0,2.5),
            ('hold_upright',0,2.),('pour_again',115,4.),('settle',0,4.)]
    endpoints={}
    for name,angle,duration in stages:
        scene.set_tilt(angle)
        for i in range(round(duration/scene.frame_dt)):
            start=time.perf_counter();scene.step();wp.synchronize()
            timings.append((time.perf_counter()-start)*1000)
            if i%15==0:
                row=scene.status();row['phase']=name;samples.append(row)
                if not row['finite']:raise RuntimeError('Non-finite fluid state')
        endpoints[name]=scene.status();print(name,json.dumps(endpoints[name]),flush=True)
    first=endpoints['pour'];after=endpoints['return'];held=endpoints['hold_upright'];last=endpoints['settle']
    checks={
        'rest_retains_all_water':abs(endpoints['rest']['bottle_ml']-scene.volume_ml)<.2,
        'rest_cup_empty':endpoints['rest']['cup_ml']==0,
        'tilting_delivers_water':first['cup_ml']>50,
        'water_remains_for_stop_check':after['bottle_ml']>10,
        'upright_stops_outflow':abs(held['bottle_ml']-after['bottle_ml'])<.5 and abs(held['cup_ml']-after['cup_ml'])<.5,
        'second_pour_resumes':endpoints['pour_again']['cup_ml']>held['cup_ml']+10,
        'cup_captures_over_95_percent':last['cup_ml']>scene.volume_ml*.95,
        'no_wall_penetration_over_0_1mm':max(s['max_wall_penetration_mm'] for s in samples)<.1,
        'no_floor_tunneling':min(s['min_height_m'] for s in samples)>=0,
        'all_particles_finite':all(s['finite'] for s in samples),
        'mass_conserved':all(abs(sum(s[k] for k in ('bottle_ml','cup_ml','airborne_ml','spilled_ml'))-scene.volume_ml)<1.e-6 for s in samples),
    }
    settled_positions=scene.state.particle_q.numpy()
    # Fresh reset must restore source poses and every original water particle.
    scene.reset()
    checks['reset_restores_water']=bool(np.array_equal(scene.state.particle_q.numpy(),scene.initial_points))
    np.savez_compressed(OUTPUT/'validated_final_state.npz',positions=settled_positions)
    result={'pass':all(checks.values()),'checks':checks,'endpoints':endpoints,'samples':samples,
        'versions':{k:metadata.version(k) for k in ('newton','warp-lang','usd-core')},
        'device':wp.get_device().name,'particle_spacing_m':scene.spacing,
        'particles':scene.model.particle_count,'substeps':scene.substeps,'iterations':scene.solver.iterations,
        'cuda_graph':scene.graph is not None,'simulation_duration_s':sum(x[2] for x in stages),
        'physics_step_s':scene.frame_dt,'timing_includes_cuda_sync':True,'rendering_included':False,
        'warmup_steps_excluded':60,'timing_ms':{'mean':float(np.mean(timings[60:])),
        'p95':float(np.quantile(timings[60:],.95)),'max':float(max(timings[60:]))}}
    (OUTPUT/'validation.json').write_text(json.dumps(result,indent=2))
    print('CHECKS',json.dumps(checks),flush=True)
    if not result['pass']:raise SystemExit(1)

if __name__=='__main__':main()
