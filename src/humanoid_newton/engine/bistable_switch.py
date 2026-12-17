"""Passive snap spring for a fixed-base rocker, with no actuator or task-state drive."""
import math
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

FIELDS={'kind','joint','detent_rad','stiffness_nm_per_rad','damping_nm_s_per_rad'}


def validate_bistable_switch(spec):
    if not isinstance(spec,dict) or set(spec)-FIELDS-{'reference'} or not FIELDS<=set(spec):
        raise ValueError('Bistable switch requires kind, joint, detent_rad, stiffness and damping')
    if spec['kind']!='bistable_switch' or not isinstance(spec['joint'],str) or not spec['joint']:
        raise ValueError('Invalid bistable switch joint')
    values=[spec[k] for k in ['detent_rad','stiffness_nm_per_rad','damping_nm_s_per_rad']]
    if any(type(v) not in (float,int) or not math.isfinite(v) for v in values) or min(values[:2])<=0 or values[2]<0:
        raise ValueError('Invalid bistable spring parameters')


def spring_torque(q,qd,spec):
    a=spec['detent_rad']
    return spec['stiffness_nm_per_rad']*q*(1-(q/a)**2)-spec['damping_nm_s_per_rad']*qd


@wp.kernel
def _apply(q:wp.array(dtype=wp.float32),qd:wp.array(dtype=wp.float32),
           rows:wp.array2d(dtype=wp.int32),params:wp.array2d(dtype=wp.float32),
           axes:wp.array(dtype=wp.vec3),body_f:wp.array(dtype=wp.spatial_vector),stats:wp.array2d(dtype=wp.float32)):
    i=wp.tid();x=q[rows[i,0]];v=qd[rows[i,1]];a=params[i,0]
    torque=params[i,1]*x*(1.-(x/a)*(x/a))-params[i,2]*v
    wp.atomic_min(stats,i,0,x);wp.atomic_max(stats,i,1,x)
    wp.atomic_max(stats,i,2,wp.abs(v));wp.atomic_max(stats,i,3,wp.abs(torque))
    couple=torque*axes[i]
    wp.atomic_add(body_f,rows[i,2],wp.spatial_vector(wp.vec3(0.),couple))
    if rows[i,3]>=0:wp.atomic_add(body_f,rows[i,3],wp.spatial_vector(wp.vec3(0.),-couple))


class BistableSwitches:
    def __init__(self,model,specs):
        labels=list(model.joint_label);qa=model.joint_q_start.numpy();va=model.joint_qd_start.numpy()
        parent=model.joint_parent.numpy();child=model.joint_child.numpy();X=model.joint_X_p.numpy()
        axes=model.joint_axis.numpy();bodies=model.body_q.numpy();rows=[];world_axes=[]
        for spec in specs:
            validate_bistable_switch({k:v for k,v in spec.items() if k!='joint_path'})
            if labels.count(spec['joint_path'])!=1:raise ValueError('Switch hinge not found once')
            j=labels.index(spec['joint_path']);p=int(parent[j]);r=Rotation.from_quat(X[j,3:])
            if p>=0:
                # The fixture base is welded to the world by the registered USD.
                r=Rotation.from_quat(bodies[p,3:])*r
            rows.append([qa[j],va[j],child[j],p]);world_axes.append(r.apply(axes[va[j]]))
        self.rows=wp.array(np.asarray(rows,np.int32),dtype=wp.int32,device=model.device)
        self.axes=wp.array(np.asarray(world_axes,np.float32),dtype=wp.vec3,device=model.device)
        self.params=wp.array(np.asarray([[s['detent_rad'],s['stiffness_nm_per_rad'],s['damping_nm_s_per_rad']] for s in specs],np.float32),dtype=wp.float32,device=model.device)
        self.count=len(specs)
        self.stats=wp.array(np.tile([np.inf,-np.inf,0.,0.],(self.count,1)).astype(np.float32),device=model.device)

    def read_period_stats(self):
        values=self.stats.numpy().tolist()
        self.stats.assign(np.tile([np.inf,-np.inf,0.,0.],(self.count,1)).astype(np.float32))
        return [dict(q_min=r[0],q_max=r[1],peak_speed_radps=r[2],peak_torque_nm=r[3]) for r in values]

    def apply(self,state):
        wp.launch(_apply,dim=self.count,device=self.params.device,
            inputs=[state.joint_q,state.joint_qd,self.rows,self.params,self.axes],outputs=[state.body_f,self.stats])
