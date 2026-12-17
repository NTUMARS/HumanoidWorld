"""Opt-in current-period contact impulse measurements, independent of physics buffers.

SolverMuJoCo.update_contacts converts the last native constraint forces. Sample
that conversion after every solver substep into a private Contacts object, then
integrate force magnitudes. Nothing is written to the solver's contact buffer,
state, controls or model. A reset starts a new period; no touch history survives.
"""
import re

import numpy as np
import warp as wp


@wp.kernel
def accumulate_contact_impulses(count: wp.array[int], shape0: wp.array[int], shape1: wp.array[int],
        force: wp.array[wp.spatial_vector], groups: wp.array[int], target: wp.array[int],
        shape_body: wp.array[int], dt: float, impulses: wp.array[float],
        body_impulses: wp.array[float], samples: wp.array[int]):
    i = wp.tid()
    if i == 0:
        samples[0] += 1
    if i >= count[0]:
        return
    a, b = shape0[i], shape1[i]
    if a<0 or b<0 or a>=groups.shape[0] or b>=groups.shape[0]:
        return
    sensed = int(-1)
    if target[a] != 0 and groups[b] >= 0:
        sensed = b
    elif target[b] != 0 and groups[a] >= 0:
        sensed = a
    if sensed >= 0:
        f = force[i]
        impulse = dt * wp.length(wp.vec3(f[0], f[1], f[2]))
        wp.atomic_add(impulses, groups[sensed], impulse)
        wp.atomic_add(body_impulses, shape_body[sensed], impulse)


class ContactImpulseSensor:
    def __init__(self, model, solver, config):
        import newton
        self.solver, self.config = solver, config
        self.labels = list(model.body_label)
        self.names = list(config['groups'])
        patterns = [re.compile(config['groups'][name]) for name in self.names]
        target = re.compile(config['target_body_regex'])
        shape_body = np.asarray(model.shape_body.numpy(),int)
        groups, targets = np.full(len(shape_body),-1,np.int32),np.zeros(len(shape_body),np.int32)
        for i, body in enumerate(shape_body):
            if body < 0:
                continue
            label = self.labels[body]
            matches = [j for j,p in enumerate(patterns) if p.search(label)]
            if len(matches)>1:
                raise ValueError(f'Overlapping contact impulse groups: {label}')
            if matches:
                groups[i] = matches[0]
            targets[i] = bool(target.search(label))
        if not targets.any() or any(not np.any(groups==i) for i in range(len(self.names))):
            raise ValueError('Contact impulse target/groups must resolve to registered shapes')
        self.groups = wp.array(groups,dtype=int,device=model.device)
        self.target = wp.array(targets,dtype=int,device=model.device)
        self.shape_body = model.shape_body
        self.impulses = wp.zeros(len(self.names),dtype=float,device=model.device)
        self.body_impulses = wp.zeros(len(self.labels),dtype=float,device=model.device)
        self.samples = wp.zeros(1,dtype=int,device=model.device)
        self.scratch = newton.Contacts(solver.get_max_contact_count(),0,device=model.device,
                                      requested_attributes={'force'})
        self.substep_dt_s = None

    def reset(self):
        self.impulses.zero_()
        self.body_impulses.zero_()
        self.samples.zero_()

    def sample(self, state, dt):
        self.substep_dt_s = float(dt)
        # Never pass the manager's live contact buffer: conversion rewrites its
        # geometry as well as forces, even with use_mujoco_contacts=False.
        self.solver.update_contacts(self.scratch,state)
        wp.launch(accumulate_contact_impulses,dim=self.scratch.rigid_contact_max,
            inputs=[self.scratch.rigid_contact_count,self.scratch.rigid_contact_shape0,
                    self.scratch.rigid_contact_shape1,self.scratch.force,self.groups,self.target,
                    self.shape_body,dt],outputs=[self.impulses,self.body_impulses,self.samples],
            device=self.impulses.device)

    def read(self, step_id):
        count = int(self.samples.numpy()[0])
        duration = count * (self.substep_dt_s or 0.)
        impulse, bodies = self.impulses.numpy(),self.body_impulses.numpy()
        if duration<=0 or not np.isfinite(impulse).all() or not np.isfinite(bodies).all():
            raise ValueError('Missing or nonfinite current-period contact impulse samples')
        return dict(step_id=int(step_id),duration_s=duration,solver_samples=count,
            measurement='Current period integral of native applied contact force magnitudes; private sensor buffer',
            impulse_n_s=dict(zip(self.names,map(float,impulse))),
            mean_force_n=dict(zip(self.names,map(float,impulse/duration))),
            body_mean_force_n={name:float(value/duration) for name,value in zip(self.labels,bodies) if value>0.})
