"""Measured A26 task checker, shared by live tests and recorded expert validation.

Camera brightness and a policy's declared success are never inputs. The switch
angle, integrated index contact, room contacts, pelvis height and root speed
come from the native simulation or their recorded measurement fields.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Observation:
    time_s: float
    switch_angle_rad: float
    index_contact: bool
    unintended_contacts: int
    pelvis_z_m: float
    base_speed_mps: float

    @classmethod
    def from_env(cls, env):
        import numpy as np
        state=env.task_state()
        return cls(float(env.scene.sim_time_s),float(state['switch_angle_rad']),bool(state['index_contact_observed']),
            int(state['bad_contacts']),float(env.robot.obs['floating_base_pose'][2]),
            float(np.linalg.norm(env.robot.base_velocity()[:3])))

    @classmethod
    def from_frame(cls, frame):
        state=frame['a26_task']
        measurements={p['name']:p['measured'] for p in frame['native_success_observation']['predicates']}
        return cls(float(frame['sim_time_s']),float(state['switch_angle_rad']),bool(state['index_contact_observed']),
            int(state['bad_contacts']),float(measurements['standing']['pelvis_z_m']),
            float(measurements['stable']['base_speed_mps']))


class A26Checker:
    def __init__(self, *, fps=50.,on_angle_rad=-.06,min_pelvis_z_m=.6,max_speed_mps=.03,hold_s=.3):
        self.fps=float(fps);self.on_angle=float(on_angle_rad);self.min_z=float(min_pelvis_z_m)
        self.max_speed=float(max_speed_mps);self.hold_s=float(hold_s)
        self.required_ticks=math.ceil(self.hold_s*self.fps-1e-9)
        self.last_time=None;self.stable_ticks=0;self.ever_success=False;self.last={}

    def update(self, observation: Observation):
        x=observation
        if not all(math.isfinite(v) for v in [x.time_s,x.switch_angle_rad,x.pelvis_z_m,x.base_speed_mps]):
            raise ValueError('Non-finite native checker measurement')
        if x.unintended_contacts<0 or x.base_speed_mps<0:raise ValueError('Invalid native checker measurement')
        if self.last_time is not None:
            delta=x.time_s-self.last_time
            if delta<=0:raise ValueError('Checker observations must advance in time')
            if not math.isclose(delta,1/self.fps,abs_tol=1e-6):
                self.stable_ticks=0  # missing frames must not manufacture a continuous hold
        predicates=dict(switch_on=x.switch_angle_rad<=self.on_angle,contact_driven=x.index_contact,
            room_clear=x.unintended_contacts==0,standing=x.pelvis_z_m>=self.min_z,stable=x.base_speed_mps<self.max_speed)
        passed=all(predicates.values());self.stable_ticks=self.stable_ticks+1 if passed else 0
        success=self.stable_ticks>=self.required_ticks
        self.ever_success=self.ever_success or success;self.last_time=x.time_s
        self.last=dict(success=success,ever_success=self.ever_success,predicates=predicates,
            stable_ticks=self.stable_ticks,required_ticks=self.required_ticks,time_s=x.time_s,
            measurements=dict(switch_angle_rad=x.switch_angle_rad,index_contact=x.index_contact,
                unintended_contacts=x.unintended_contacts,pelvis_z_m=x.pelvis_z_m,base_speed_mps=x.base_speed_mps))
        return self.last
