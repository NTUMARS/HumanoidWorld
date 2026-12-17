"""Room008 contact-driven light-switch task (prototype, native qualification required)."""
import json
from pathlib import Path
import numpy as np
from humanoid_newton.env.task_env import TaskEnv,ExpertFailure
from humanoid_newton.expert import walk_to
from humanoid_newton.expert.finger_press import FingerPressIK,PRESS_HAND
from humanoid_newton.expert.hand_frames import OPEN_THUMB_OPPOSED
from humanoid_newton.expert.whole_body import BODY_JOINTS


class a26_turn_on_light(TaskEnv):
    read_contacts=True
    read_contact_impulses=True

    def __init__(self,config,run=None):
        run=dict(run or {});run.setdefault('arm_control','reference_pd');run.setdefault('frame_fps',30)
        super().__init__(config,run)
        self.bad_contacts=[];self.index_contact=False;self.events=[];self.ik=None;self.sweep=None;self.stance_hold=None

    def start_hands(self):return OPEN_THUMB_OPPOSED.copy(),OPEN_THUMB_OPPOSED.copy()

    def start_upper_body(self):
        import yaml
        from humanoid_newton.runtime.project_catalog import asset_file
        q=np.array(yaml.safe_load(asset_file('robot:g1','inspire_controller_config').read_text())['DEFAULT_DOF_ANGLES'])
        for side,roll in [('left',.4),('right',-.4)]:
            for joint,value in [('shoulder_pitch',0.),('shoulder_roll',roll),('elbow',1.1),('wrist_pitch',0.),('wrist_yaw',0.)]:
                if side=='right' and joint=='shoulder_pitch':
                    value=float(self.config['expert'].get('walk_right_shoulder_pitch_rad',0.))
                    if not np.isfinite(value):raise ValueError('Ready shoulder pitch must be finite')
                q[BODY_JOINTS.index(side+'_'+joint+'_joint')]=value
        return q

    def task_state(self):
        q=float(self.scene.joint_q('rocker_hinge'))
        return dict(switch_angle_rad=q,light_on=q<=self.config['success']['on_angle_rad'],
            index_contact_observed=self.index_contact,bad_contacts=len(self.bad_contacts))

    def frame_state(self):
        from humanoid_newton.collect.hybrid_recording import snapshot_reference_pd_command
        result=super().frame_state()
        if self.robot.arm_control=='reference_pd':result.update(snapshot_reference_pd_command(self.robot))
        result['a26_task']=self.task_state()
        if getattr(self,'reward',None) is not None:
            success=bool(self.run_reward())
            result['native_success_observation']=dict(success=success,physics_step=self.scene.physics_step,
                sim_time_s=self.scene.sim_time_s,predicates=self.reward.summary()['predicates'])
        return result

    def on_period(self):
        if self.stage is None or self.contacts is None:return
        self._update_stance()
        mechanism=self.scene.manager._joint_behavior_runtime.bistable_switches.read_period_stats()
        self.events.append(dict(event='mechanism_period',time_s=self.scene.sim_time_s,values=mechanism,
            contact_impulses=self.contact_impulses))
        if self.contact_impulses is not None:
            impulses=self.contact_impulses['impulse_n_s']
            if impulses['right_index']>0:
                if not self.index_contact:self.events.append(dict(event='index_contact_integrated',
                    time_s=self.scene.sim_time_s,**self.contact_impulses))
                self.index_contact=True
            if impulses['other_robot']>0:
                self.bad_contacts.append(dict(time_s=self.scene.sim_time_s,
                    other='wall_switch/rocker',measurement=self.contact_impulses))
        shapes=list(self.scene.model.shape_label);labels=self.scene.labels
        for _,p in self.contacts.force_bearing_pairs():
            for own,other,other_shape in [(p.body_a,p.body_b,p.shape_b),(p.body_b,p.body_a,p.shape_a)]:
                if own<0 or '/g1/' not in labels[own]:continue
                link=labels[own];other_name=labels[other] if other>=0 else shapes[other_shape]
                if '/g1/' in other_name:
                    if '_hand_' in link and '_hand_' in other_name:continue
                    self.bad_contacts.append(dict(time_s=self.scene.sim_time_s,link=link,other=other_name,shape=shapes[other_shape]))
                    continue
                if 'ankle_roll_link' in link and any(s in shapes[other_shape].lower() for s in ['floor','ground']):continue
                if 'right_hand_index' in link and '/wall_switch/rocker' in other_name:
                    if not self.index_contact:self.events.append(dict(event='index_contact',time_s=self.scene.sim_time_s))
                    self.index_contact=True
                else:
                    row=dict(time_s=self.scene.sim_time_s,link=link,other=other_name,shape=shapes[other_shape])
                    if not self.bad_contacts or self.bad_contacts[-1]!=row:self.bad_contacts.append(row)

    def _update_stance(self):
        if self.stance_hold is None:return
        labels=list(self.scene.model.shape_label)
        floor={i for i,n in enumerate(labels) if 'floor' in n.lower() or 'ground' in n.lower()}
        poses=self.scene.body_q();points=[]
        for side in ('left','right'):
            body=side+'_ankle_roll_link'
            points.extend((body,*row) for row in self.contacts.support_points(self.scene.body_index('g1/'+body),poses,floor))
        self.robot.set_stance_reference(*self.stance_hold,support_contacts=tuple(points),support_geometry='registered_soles')

    def _root_body(self):
        root=np.asarray(self.robot.obs['floating_base_pose'],float)
        values=dict(zip(self.robot.names,self.robot.obs['body_q']))
        return root,np.array([values[n] for n in BODY_JOINTS])

    def _move(self,point,seconds,*,stop_on_light=False):
        root,body=self._root_body();normal=np.array(self.config['expert']['switch_normal_outward'])
        elevation=self.config['expert'].get('finger_elevation_rad',.45)
        axis=-np.cos(elevation)*normal+np.array([0.,0.,np.sin(elevation)])
        translation=self.stage in ('press_switch','withdraw')
        if translation:
            commands,velocities,review=self.ik.translation_path(root,body,np.asarray(point,float),seconds)
        else:
            # The stance controller is still settling when fingers preshape.
            # Plan for its held root/waist, rather than freezing that transient
            # 3-D torso roll into the eventual wall target.
            if self.stance_hold is not None:
                root=self.stance_hold[0].copy();body[:15]=self.stance_hold[1][:15]
            from humanoid_newton.tasks.a26_collision_sweep import IndexSweep
            if self.sweep is None:self.sweep=IndexSweep(self.scene.definition)
            proposals=[]
            for bend in [.6,.8,1.,1.2,1.4]:
                commands,velocities,review=self.ik.path(root,body,np.asarray(point,float),axis,seconds,curved=True,
                    elbow_flexion_rad=bend,shoulder_lead_rad=0.)
                bounded=bool(np.all(commands>=self.ik.ik.lo-1e-8) and np.all(commands<=self.ik.ik.hi+1e-8))
                geometry=self.sweep.check(self.ik,root,commands) if bounded else dict(passed=False,reason='joint_bound')
                proposals.append(dict(elbow_flexion_rad=bend,bounded=bounded,geometry=geometry))
                if geometry['passed']:break
            review['actual_start_sweep_proposals']=proposals
            if not geometry['passed']:raise ExpertFailure('No collision-free reach at the measured walking stop')
        self.events.append(dict(event='geometric_plan',stage=self.stage,time_s=self.scene.sim_time_s,**review))
        if review['max_position_error_m']>.003 or review['max_axis_error_rad']>.12:
            raise ExpertFailure('Index-tip target has no neutral-wrist geometric solution')
        # Hand over before the near-static tail of the reach. The short press
        # starts slightly into its slow onset; the canonical bounded reference
        # filter still controls the actual handoff. Native clocks are unchanged.
        if self.stage=='reach_switch':
            commands=commands[:-12];velocities=velocities[:-12]
            self.events.append(dict(event='early_reach_handoff',removed_reference_tail_s=.24))
        elif self.stage=='press_switch':
            commands=commands[9:];velocities=velocities[9:]
            self.events.append(dict(event='press_onset_handoff',removed_reference_onset_s=.18))
        elif self.stage=='withdraw':
            # Hand over to the existing stable stand before the quintic's
            # near-static tail. Recorded command/state clocks remain native.
            commands=commands[:-18];velocities=velocities[:-18]
            self.events.append(dict(event='withdraw_tail_handoff',removed_reference_tail_s=.36))
        self.robot.set_waist_reference_pd(True)
        from humanoid_newton.expert.reach import ReachPlan,execute_reach
        self.ik.ik.set(root,commands[-1]);hand_p,hand_R=self.ik.ik.pose('right_hand_base_link')
        names=[BODY_JOINTS[i] for i in self.ik.arm]
        plan=ReachPlan(side='right',success=True,status='A26 swept canonical IK proposal',joint_names=names,
            positions=commands[:,self.ik.arm],dt_s=.02,planning_wall_time_s=0.,goal_pose=np.r_[hand_p,hand_R.as_quat()],
            limits={},request=dict(pelvis_pose_world_xyz_xyzw=root[[0,1,2,4,5,6,3]],
                start_q=dict(zip(BODY_JOINTS,body))),response={})
        def stop():
            if self.bad_contacts:raise ExpertFailure('Unintended contact with room or switch frame')
            return stop_on_light and self.task_state()['light_on']
        outcome=execute_reach(self,plan,correct=True,settle=False,point_h=self.ik.point_h,
            point_rot_weight=0.,path_gain=.2,stop=stop)
        self.events.append(dict(event='canonical_point_servo',stage=self.stage,time_s=self.scene.sim_time_s,**outcome))
        if stop_on_light and self.task_state()['light_on']:
            self.events.append(dict(event='switch_on',time_s=self.scene.sim_time_s))

    def play_expert(self):
        self.bad_contacts=[];self.index_contact=False;self.events=[];self.ik=FingerPressIK();self.stance_hold=None
        e=self.config['expert'];normal=np.array(e['switch_normal_outward']);point=np.array(e['press_point_world_m'])
        self.robot.set_empty_wrist_reference([0.,0.],transition_s=.4)
        try:
            self.stage='walk_to_switch'
            walk=walk_to(self,e['dock_xy_m'],e['facing_yaw_deg'],e['speed_mps'],radius_m=.045,yaw_tol_deg=6.,
                settle_s=.2,coast_m=.02,max_walks=1,open_cmd=OPEN_THUMB_OPPOSED,upper_body=self.start_upper_body(),
                face_goal=True,straight_segment=True,slowdown_per_s=None,final_turn=False)
            self.events.append(dict(event='walk_result',time_s=self.scene.sim_time_s,**walk))
            if self.bad_contacts:raise ExpertFailure('Unintended contact during walking')
            root,body=self._root_body();self.stance_hold=(root.copy(),body.copy());self._update_stance()
            self.robot.set_arm_reference_friction('right')
            self.stage='point_index';initial=self.robot.hand_cmd()['right'].copy()
            for k in range(25):
                x=(k+1)/25;u=x*x*x*(10+x*(-15+6*x))
                self.robot.set_hands(right=(1-u)*initial+u*PRESS_HAND);self.control_period(1)
            self.stage='reach_switch';self._move(point+.080*normal,2.0)
            self.stage='press_switch';self._move(point-.010*normal,1.5,stop_on_light=True)
            if not self.task_state()['light_on']:raise ExpertFailure('Physical rocker did not cross the on detent')
            self.stage='withdraw';self._move(point+float(e.get('withdraw_clearance_m',.10))*normal,1.)
            self.stage='stand';upper=self.robot.held_command()['upper_body'][0]
            self.robot.command(mode=0,upper_body=upper);self.control_period(3)
        finally:
            self.robot.set_arm_reference_friction(None)
            import mujoco
            mujoco.mj_saveModel(self.scene.manager._solver.mj_model,str(Path(self.out_dir)/'canonical_collision_oracle.mjb'),None)
            (Path(self.out_dir)/'a26_expert_record.json').write_text(json.dumps(dict(events=self.events,bad_contacts=self.bad_contacts,
                index_contact=self.index_contact,state=self.task_state()),indent=2)+'\n')
            episode=Path(self.out_dir)/'episode'
            if episode.is_dir():
                from humanoid_newton.collect.hybrid_recording import write_reference_pd_contract
                schema=dict(contract='experimental_canonical_arm_and_stance_reference_pd_with_native_sonic_walking',
                    measured_body_joint_order=list(self.robot.names),
                    measured_body_joint_q_indices=[self.scene.joint_q_index('g1/'+n) for n in self.robot.names],
                    measured_hand_joint_q_indices={side:[self.scene.joint_q_index('g1/'+n) for n in self.robot.view.groups[side+'_hand']] for side in ('left','right')},
                    measured_body_source='frames.jsonl:joint_q_full at the identical physics_step as states.jsonl',
                    native_sonic_last_action_is_not_the_final_hybrid_motor_command=True)
                write_reference_pd_contract(episode,task_config=self.config,actuation_schema=schema,source_manifest=None)

    def run_reward(self):
        state=self.task_state();v=self.robot.base_velocity()
        return self.reward.check([self.reward.custom('switch_on',state['light_on'],angle_rad=state['switch_angle_rad']),
            self.reward.custom('contact_driven',self.index_contact),self.reward.custom('room_clear',not self.bad_contacts),
            self.reward.standing(),self.reward.custom('stable',np.linalg.norm(v[:3])<.03,base_speed_mps=float(np.linalg.norm(v[:3])))])
