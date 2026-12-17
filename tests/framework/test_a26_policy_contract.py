"""The A26 ACT labels preserve controller inputs without exposing task truth."""
import numpy as np
import pytest

from evaluation.a26.contract import action_from_packet, apply_action


def packet(stance=False):
    row=dict(planner_command=dict(coordinate_frame='world',mode=1,movement=[1.,0.,0.],facing_yaw=.3,
        speed=.3,height=None,upper_body=[np.arange(17).tolist(),np.zeros(17).tolist()]),
        inspire_cmd=dict(left=[1.]*6,right=[.2]*6),arm_contact_force_reference={},
        arm_reference_applied={'arm':dict(ddq=0.)},stance_reference_target=None,waist_reference_applied=None)
    if stance:
        row['stance_reference_target']=dict(root_wxyz=[1.,2.,.8,1.,0.,0.,0.],support_feet=['left','right'],scope='full',measured_contact_loads=[])
        row['stance_reference_applied']={f'j{i}':dict(q_nominal=i*.01,dq=0.) for i in range(15)}
    return row


def test_hybrid_command_layout_and_no_task_truth_input():
    row=packet()
    a=action_from_packet(row,[])
    assert a.shape==(78,)
    assert np.array_equal(a[7:24],np.arange(17))
    assert np.array_equal(a[24:41],np.zeros(17))
    assert np.array_equal(a[41:47],np.ones(6))
    assert a[53]==a[76]==a[77]==0.
    row.update(stage='press_switch',frame_index=999,a26_task={'light_on':True},base_pose_world=[99.]*7)
    assert np.array_equal(a,action_from_packet(row,[]))


def test_held_stance_is_preserved_when_support_solver_falls_back():
    names=[f'j{i}' for i in range(15)]
    row=packet(True)
    a=action_from_packet(row,names)
    row['stance_reference_applied']=None
    assert np.array_equal(a,action_from_packet(row,names,np.arange(15)*.01))
    assert a[53]==a[76]==a[77]==1.
    assert np.array_equal(a[54:61],[1.,2.,.8,1.,0.,0.,0.])


def test_live_tuple_and_recorded_list_support_are_equivalent():
    row=packet(True)
    names=[f'j{i}' for i in range(15)]
    recorded=action_from_packet(row,names)
    row['stance_reference_target']['support_feet']=('left','right')
    assert np.array_equal(recorded,action_from_packet(row,names))


def test_unrepresented_controller_inputs_are_refused():
    row=packet()
    row['arm_reference_applied']['arm']['ddq']=1.
    with pytest.raises(AssertionError):action_from_packet(row,[])
    row=packet()
    row['arm_contact_force_reference']={'right':[0.,0.,1.]}
    with pytest.raises(AssertionError):action_from_packet(row,[])


def test_changed_stance_target_is_not_silently_filled():
    row=packet(True)
    names=[f'j{i}' for i in range(15)]
    with pytest.raises(AssertionError):action_from_packet(row,names,np.ones(15))


def test_stance_waist_priority_over_streamed_upper_body():
    from humanoid_newton.env.robot import UPPER_BODY
    from humanoid_newton.expert.whole_body import BODY_JOINTS
    class Robot:
        names=list(BODY_JOINTS)
        obs={'body_q':np.zeros(29)}
        def command(self,**kwargs):self.commanded=kwargs
        def set_hands(self,*args):pass
        def set_arm_reference_friction(self,*args):pass
        def set_waist_reference_pd(self,*args):pass
    class Env:
        robot=Robot()
        stance_hold=None
        def _update_stance(self):pass
    env=Env()
    action=np.zeros(78)
    action[6]=-1.
    action[53]=1.
    action[57]=1.
    action[61:76]=np.arange(15)*.01
    action[7:24]=.7
    apply_action(env,action)
    q=env.stance_hold[1]
    assert np.array_equal(q[:15],action[61:76])
    assert np.allclose(q[15:],.7)
