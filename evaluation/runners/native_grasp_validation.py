"""Opt-in native geometry and evidence gates for the existing rigid-bottle probe.

CPU forward queries use the simulator's compiled MuJoCo geometry without time
integration. They screen proposals; live force-supported contacts and retention
remain separate evidence. This module is experimental and never production.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


class GraspValidationFailure(RuntimeError):
    """A configured stage gate failed without qualifying a grasp."""


class NativeGraspValidation:
    def __init__(self, manager, view, target_body, output, protocol, dt):
        self.manager, self.view, self.output, self.protocol = manager, view, Path(output), protocol
        self.dt, self.phase = float(dt), 'initial_settle'
        self.model = view.solver.mj_model
        self.data = mujoco.MjData(self.model)
        self.newton = manager.get_model()
        self.labels = list(self.newton.body_label)
        self.body_map = view.solver.mjc_body_to_newton.numpy()[0].copy()
        self.geom_map = view.solver.mjc_geom_to_newton_shape.numpy()[0].copy()
        self.target_body = target_body
        self.target_geoms = {g for g in range(self.model.ngeom)
            if self.body_map[self.model.geom_bodyid[g]] == target_body}
        self.robot_geoms = {g for g in range(self.model.ngeom)
            if self.body_map[self.model.geom_bodyid[g]] >= 0
            and '/g1/' in self.labels[self.body_map[self.model.geom_bodyid[g]]]}
        self.hand_body = next(i for i,n in enumerate(self.labels) if n.endswith('/g1/right_hand_base_link'))
        self.hand_geoms = {g for g in self.robot_geoms if self.link(g).startswith('right_hand_')}
        self.hand_bodies = {i for i,n in enumerate(self.labels)
                           if n.rsplit('/',1)[-1].startswith(('right_hand_','left_hand_'))}
        self.foot_geoms = {g for g in self.robot_geoms if self.link(g).endswith('ankle_roll_link')}
        self.rows, self.screens, self.wrap_points_object = [], [], None
        self.source_support = set()
        self.latest_qpos = None
        self.object_before_approach = None
        self.raw = (self.output/'native_validation_steps.jsonl').open('w')
        self.mapping = (self.output/'validation_video_frames.jsonl').open('w')
        self.screen_file = (self.output/'native_geometry_screens.jsonl').open('w')
        self.measurement = json.loads(Path(protocol['hand_measurement_file']).read_text())['hand_measurements']['right']
        mujoco.mj_saveModel(self.model,str(self.output/'native_model.mjb'))
        (self.output/'native_model_mapping.json').write_text(json.dumps(dict(body_map=self.body_map.tolist(),
            geom_map=self.geom_map.tolist(),body_labels=self.labels,qindices=view.qindices,groups=view.groups,dt_s=self.dt),indent=2))

    def link(self, geom):
        body=int(self.body_map[self.model.geom_bodyid[geom]])
        return self.labels[body].rsplit('/',1)[-1] if body>=0 else 'world'

    def set_phase(self, phase):
        self.phase=phase

    def capture(self, step, obs, snapshot, commands, reference=None, desired=None):
        poses=self.manager.get_state_0().body_q.numpy()
        self.latest_qpos=self.view.solver.mjw_data.qpos.numpy()[0].copy()
        hand, target=poses[self.hand_body],poses[self.target_body]
        contacts=[]
        shape_body=self.newton.shape_body.numpy()
        target_shapes=set(np.flatnonzero(shape_body==self.target_body))
        target_links=[]
        for pair,force in zip(snapshot.pairs,snapshot.spatial_forces_native or ()):
            magnitude=float(np.linalg.norm(force[:3]))
            if magnitude<=self.protocol['gates']['minimum_force_n']:
                continue
            entry=dict(shape_a=pair.shape_a,shape_b=pair.shape_b,
                       body_a=self.labels[pair.body_a] if pair.body_a>=0 else 'world',
                       body_b=self.labels[pair.body_b] if pair.body_b>=0 else 'world',
                       force_native=list(force),point_force_norm_n=magnitude)
            if pair.body_a in self.hand_bodies or pair.body_b in self.hand_bodies or self.target_body in (pair.body_a,pair.body_b):
                contacts.append(entry)
            if self.target_body in (pair.body_a,pair.body_b):
                other=pair.body_b if pair.body_a==self.target_body else pair.body_a
                other_shape=pair.shape_b if pair.shape_a in target_shapes else pair.shape_a
                link=self.labels[other].rsplit('/',1)[-1] if other>=0 else 'world'
                if link.startswith('right_hand_'):
                    target_links.append(link)
                elif '/g1/' not in (self.labels[other] if other>=0 else '') and self.phase=='initial_settle':
                    self.source_support.add(int(other_shape))
        supported=any((c['shape_a'] in target_shapes and c['shape_b'] in self.source_support)
                      or (c['shape_b'] in target_shapes and c['shape_a'] in self.source_support) for c in contacts)
        row=dict(step=step,sim_time_s=step*self.dt,phase=self.phase,
                 body_q=np.asarray(obs['body_q']).tolist(),body_dq=np.asarray(obs['body_dq']).tolist(),
                 root=np.asarray(obs['floating_base_pose']).tolist(),
                 right_hand_q=np.asarray(obs['right_hand_q']).tolist(),left_hand_q=np.asarray(obs['left_hand_q']).tolist(),
                 hand_pose_xyz_xyzw=hand.tolist(),object_pose_xyz_xyzw=target.tolist(),
                 native_qpos=self.latest_qpos.tolist(),applied_torque_nm=commands,
                 selected_reference=None if reference is None else np.asarray(reference).tolist(),
                 desired_hand_position=None if desired is None else np.asarray(desired[0]).tolist(),
                 target_hand_links=sorted(set(target_links)),source_supported=supported,contacts=contacts)
        self.raw.write(json.dumps(row,separators=(',',':'))+'\n')
        self.rows.append(row)
        if self.phase in ('approach_object','settle_hand') and self.object_before_approach is not None:
            displacement=float(np.linalg.norm(target[:3]-self.object_before_approach[:3]))
            if displacement>self.protocol['gates']['preclose_displacement_max_m']:
                raise GraspValidationFailure(f'Object displaced before closure: {displacement} m at step {step}')
        if self.phase in ('orient_hand','approach_object','settle_hand','open_preshape'):
            hits=[c for c in contacts if c['body_a'].rsplit('/',1)[-1].startswith(('right_hand_','left_hand_'))
                  or c['body_b'].rsplit('/',1)[-1].startswith(('right_hand_','left_hand_'))]
            if hits:
                raise GraspValidationFailure(f'Hand clearance failed during {self.phase} at step {step}: {hits[0]}')
        if self.phase in ('approach_object','settle_hand','close_hand') and self.wrap_points_object is not None:
            self.require_enclosure(row)

    def frame(self, video_frame, step):
        self.mapping.write(json.dumps(dict(frame=video_frame,step=step,sim_time_s=step*self.dt,phase=self.phase))+'\n')

    def _forward(self, row=None, hand=None):
        if self.latest_qpos is None:
            raise GraspValidationFailure('No completed native state for geometry screening')
        self.data.qpos[:]=self.latest_qpos
        if row is not None:
            for name,value in zip(self.view.groups['body'],row):
                self.data.qpos[self.view.qindices[name]]=value
        if hand is not None:
            for name,value in zip(self.view.groups['right_hand'],hand):
                self.data.qpos[self.view.qindices[name]]=value
            # Source hand couplings are linear, zero-reference joint equalities.
            # Refuse unknown relationships rather than guessing finger geometry.
            for i in range(self.model.neq):
                if self.model.eq_type[i]!=mujoco.mjtEq.mjEQ_JOINT:
                    continue
                a,b=int(self.model.eq_obj1id[i]),int(self.model.eq_obj2id[i])
                if b<0 or not self.model.joint(a).name.startswith('g1_right_hand_'):
                    continue
                coefficients=self.model.eq_data[i,:5]
                if abs(coefficients[0])>1e-12 or np.any(np.abs(coefficients[2:])>1e-12):
                    raise GraspValidationFailure('Unsupported native finger coupling')
                qa,qb=int(self.model.jnt_qposadr[a]),int(self.model.jnt_qposadr[b])
                if abs(self.model.qpos0[qa])+abs(self.model.qpos0[qb])>1e-12:
                    raise GraspValidationFailure('Nonzero native coupling reference requires an adapter')
                self.data.qpos[qa]=coefficients[1]*self.data.qpos[qb]
        self.data.qvel[:]=0.
        mujoco.mj_forward(self.model,self.data)

    def _contacts(self, allow_target=False):
        rows=[]
        for contact in self.data.contact:
            a,b=int(contact.geom1),int(contact.geom2)
            if not ({a,b}&self.robot_geoms) or float(contact.dist)>=-self.protocol['gates']['penetration_tolerance_m']:
                continue
            if {a,b}&self.foot_geoms and len({a,b}&self.robot_geoms)==1:
                continue
            if allow_target and {a,b}&self.hand_geoms and {a,b}&self.target_geoms:
                continue
            rows.append(dict(a=self.link(a),b=self.link(b),geom_a=int(a),geom_b=int(b),
                geom_name_a=self.model.geom(a).name,geom_name_b=self.model.geom(b).name,distance_m=float(contact.dist)))
        return rows

    def screen_path(self, path, name, hand):
        indices=range(len(path))
        self._forward()
        poses=self.manager.get_state_0().body_q.numpy()
        native_hand=next(i for i,n in enumerate(self.body_map) if n==self.hand_body)
        mismatch=float(np.linalg.norm(self.data.xpos[native_hand]-poses[self.hand_body][:3]))
        if mismatch>self.protocol['gates']['native_frame_tolerance_m']:
            raise GraspValidationFailure(f'Native CPU geometry mirror mismatch {mismatch} m')
        for index in indices:
            self._forward(path[index],hand)
            collisions=self._contacts()
            if collisions:
                evidence=dict(name=name,passed=False,sample=index,samples=len(path),collisions=collisions[:8])
                self.screen_file.write(json.dumps(evidence)+'\n');self.screens.append(evidence)
                raise GraspValidationFailure(f'Native {name} sweep rejected sample {index}: {collisions[0]}')
        evidence=dict(name=name,passed=True,samples=len(path),mirror_position_error_m=mismatch)
        self.screen_file.write(json.dumps(evidence)+'\n');self.screens.append(evidence)

    def screen_preshape(self, row, opened, opposed):
        for alpha in np.linspace(0,1,self.protocol['sweep_samples']):
            self._forward(row,np.asarray(opened)+alpha*(np.asarray(opposed)-opened))
            collisions=self._contacts()
            if collisions:
                raise GraspValidationFailure(f'Native thumb-preshape sweep rejected: {collisions[0]}')
        evidence=dict(name='thumb_preshape',passed=True,samples=self.protocol['sweep_samples'])
        self.screens.append(evidence);self.screen_file.write(json.dumps(evidence)+'\n')

    def verify_open(self, expected):
        row=self.rows[-1]
        error=max(float(np.max(np.abs(np.asarray(row['right_hand_q'])-expected))),
                  float(np.max(np.abs(np.asarray(row['left_hand_q'])-self.protocol['open_hand_rad']))))
        poses=self.manager.get_state_0().body_q.numpy()
        points=[]
        for endpoint in self.measurement['aperture_endpoints']:
            body=next(i for i,n in enumerate(self.labels) if n.endswith('/g1/'+endpoint['body']))
            pose=poses[body]
            points.append(Rotation.from_quat(pose[3:]).apply(endpoint['local_point_m'])+pose[:3])
        aperture=float(np.linalg.norm(points[0]-points[1]))
        if error>self.protocol['gates']['open_error_max_rad'] or aperture<self.protocol['gates']['aperture_min_m']:
            raise GraspValidationFailure(f'Open-hand gate failed: error {error} rad, aperture {aperture} m')
        return dict(open_error_rad=error,aperture_m=aperture)

    def measured_support_obstacles(self):
        """Conservative world AABBs from the actual compiled supporting mesh."""
        self._forward()
        obstacles=[]
        for geom,shape in enumerate(self.geom_map):
            if int(shape) not in self.source_support:
                continue
            if self.model.geom_type[geom]!=mujoco.mjtGeom.mjGEOM_MESH:
                raise GraspValidationFailure('Support AABB adapter currently requires a native mesh')
            mesh=int(self.model.geom_dataid[geom]);start=int(self.model.mesh_vertadr[mesh])
            vertices=self.model.mesh_vert[start:start+int(self.model.mesh_vertnum[mesh])]
            world=vertices@self.data.geom_xmat[geom].reshape(3,3).T+self.data.geom_xpos[geom]
            obstacles.append(dict(name=f'native_support_shape_{shape}',min=world.min(0).tolist(),max=world.max(0).tolist()))
        if not obstacles:
            raise GraspValidationFailure('Measured support has no native planning geometry')
        (self.output/'measured_support_obstacles.json').write_text(json.dumps(obstacles,indent=2))
        return obstacles

    def closure_admission(self, opened, closed, row=None, admit=True):
        witnesses={}
        native_hand=next(i for i,n in enumerate(self.body_map) if n==self.hand_body)
        native_object=next(i for i,n in enumerate(self.body_map) if n==self.target_body)
        for alpha in np.linspace(0,1,self.protocol['sweep_samples']):
            self._forward(row=row,hand=np.asarray(opened)+alpha*(np.asarray(closed)-opened))
            forbidden=self._contacts(allow_target=True)
            if forbidden:
                evidence=dict(name='closure_admission' if admit else 'grasp_goal_screen',passed=False,
                              alpha=float(alpha),collisions=forbidden,row=None if row is None else np.asarray(row).tolist())
                self.screens.append(evidence);self.screen_file.write(json.dumps(evidence)+'\n')
                raise GraspValidationFailure(f'Native closure sweep rejected: {forbidden[0]}')
            for c in self.data.contact:
                pair={int(c.geom1),int(c.geom2)}
                if not (pair&self.hand_geoms and pair&self.target_geoms) or float(c.dist)>-self.protocol['gates']['predicted_wrap_depth_m']:
                    continue
                other=next(g for g in pair if g in self.hand_geoms)
                link=self.link(other)
                if not any(part in link for part in ('thumb','index','middle','ring','pinky')):
                    continue
                hand_rotation=Rotation.from_quat(self.data.xquat[native_hand][[1,2,3,0]])
                object_rotation=Rotation.from_quat(self.data.xquat[native_object][[1,2,3,0]])
                local=hand_rotation.inv().apply(np.asarray(c.pos)-self.data.xpos[native_hand])
                if np.all(local>=self.measurement['enclosure_lower_m']) and np.all(local<=self.measurement['enclosure_upper_m']):
                    witnesses[link]=object_rotation.inv().apply(np.asarray(c.pos)-self.data.xpos[native_object]).tolist()
        fingers={finger for link in witnesses for finger in ('index','middle','ring','pinky') if finger in link}
        thumb=any('thumb' in link for link in witnesses)
        evidence=dict(name='closure_admission' if admit else 'grasp_goal_screen',predicted_contact_links=sorted(witnesses),fingers=sorted(fingers),thumb=thumb,
                      samples=self.protocol['sweep_samples'],scope='static geometry; not live contacts or force closure')
        self.screen_file.write(json.dumps(evidence)+'\n');self.screens.append(evidence)
        if not thumb or len(fingers)<self.protocol['gates']['minimum_wrap_fingers']:
            raise GraspValidationFailure(f'Closure geometry has insufficient calibrated wrap witnesses: {evidence}')
        if not admit:
            return evidence
        self.wrap_points_object=np.asarray(list(witnesses.values()))
        self.require_enclosure(self.rows[-1])
        (self.output/'admitted_wrap_points_object.json').write_text(json.dumps(dict(witnesses=witnesses,
            hand_measurement=self.measurement),indent=2))

    def require_enclosure(self,row):
        hand,target=np.asarray(row['hand_pose_xyz_xyzw']),np.asarray(row['object_pose_xyz_xyzw'])
        world=Rotation.from_quat(target[3:]).apply(self.wrap_points_object)+target[:3]
        local=Rotation.from_quat(hand[3:]).inv().apply(world-hand[:3])
        if not (np.all(local>=self.measurement['enclosure_lower_m']) and np.all(local<=self.measurement['enclosure_upper_m'])):
            raise GraspValidationFailure(f'Measured wrap enclosure lost at step {row["step"]}')

    def verify_stopped(self,phase):
        count=int(round(self.protocol['gates']['stationary_window_s']/self.dt))
        rows=[r for r in self.rows if r['phase']==phase][-count:]
        if len(rows)<count:
            raise GraspValidationFailure('Insufficient contiguous stopped-state evidence')
        for key in ('hand_pose_xyz_xyzw','object_pose_xyz_xyzw'):
            xyz=np.asarray([r[key][:3] for r in rows])
            span=float(np.linalg.norm(np.ptp(xyz,axis=0)))
            if span>self.protocol['gates']['stationary_span_m']:
                raise GraspValidationFailure(f'{key} not stopped: span {span} m')
        if not self.source_support:
            raise GraspValidationFailure('No measured initial object support identity')

    def verify_closure(self):
        count=int(round(self.protocol['gates']['contact_dwell_s']/self.dt))
        rows=self.rows[-count:]
        if len(rows)!=count or any(r['phase'] not in ('close_hand','lift_check') for r in rows):
            raise GraspValidationFailure('Insufficient contiguous live grasp evidence')
        for row in rows:
            links=row['target_hand_links']
            fingers={f for link in links for f in ('index','middle','ring','pinky') if f in link}
            roots=any(('proximal' in link and any(f in link for f in ('index','middle','ring','pinky')))
                      or link.endswith('_base_link') for link in links)
            if not any('thumb' in link for link in links) or len(fingers)<self.protocol['gates']['minimum_wrap_fingers'] or not roots:
                raise GraspValidationFailure(f'Live opposing root/proximal wrap not retained at step {row["step"]}: {links}')
            self.require_enclosure(row)

    def verify_lift(self,start_step):
        before=next(r for r in self.rows if r['step']==start_step)
        tail=self.rows[-int(round(self.protocol['gates']['contact_dwell_s']/self.dt)):]
        self.verify_closure()
        initial=np.asarray(before['object_pose_xyz_xyzw'])
        initial_hand=np.asarray(before['hand_pose_xyz_xyzw'])
        relative0=Rotation.from_quat(initial_hand[3:]).inv().apply(initial[:3]-initial_hand[:3])
        relative_rotation0=Rotation.from_quat(initial_hand[3:]).inv()*Rotation.from_quat(initial[3:])
        rises=[];slips=[];rotations=[]
        for row in tail:
            obj,hand=np.asarray(row['object_pose_xyz_xyzw']),np.asarray(row['hand_pose_xyz_xyzw'])
            rises.append(float(obj[2]-initial[2]))
            slips.append(float(np.linalg.norm(Rotation.from_quat(hand[3:]).inv().apply(obj[:3]-hand[:3])-relative0)))
            relative_rotation=Rotation.from_quat(hand[3:]).inv()*Rotation.from_quat(obj[3:])
            rotations.append(float((relative_rotation0.inv()*relative_rotation).magnitude()))
            if row['source_supported']:
                raise GraspValidationFailure('Object still contacts its measured source support during lift')
        if min(rises)<self.protocol['gates']['lift_min_m'] or max(slips)>self.protocol['gates']['slip_max_m']:
            raise GraspValidationFailure(f'Lift retention failed: rise {min(rises)} m, slip {max(slips)} m')
        if max(rotations)>self.protocol['gates']['relative_rotation_max_rad']:
            raise GraspValidationFailure(f'Object rotation slipped during lift: {max(rotations)} rad')
        return dict(minimum_rise_m=min(rises),maximum_slip_m=max(slips),support_separated=True,
                    maximum_relative_rotation_rad=max(rotations),
                    dwell_steps=len(tail),scope='fixed-start rigid-bottle lift; not general grasp qualification')

    def close(self):
        self.raw.close();self.mapping.close();self.screen_file.close()
        (self.output/'validation_audit.json').write_text(json.dumps(dict(phase=self.phase,
            completed_steps=len(self.rows),source_support_shapes=sorted(self.source_support),screens=self.screens,
            geometry_api='MuJoCo 3.11.0 mj_forward, no CPU time integration',
            exact_encoder_consumption='not_instrumented'),indent=2))
