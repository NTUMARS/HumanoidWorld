"""Hybrid metadata remains observational and survives the real sidecar exporter."""
from types import SimpleNamespace as NS

import json
import numpy as np
import pytest

from humanoid_newton.collect.hybrid_recording import (
    G1_REFERENCE_PD_CONTRACT, snapshot_reference_pd_command, write_reference_pd_contract,
)


@pytest.mark.parametrize('mode',['reference_pd','native_policy'])
def test_a26_frame_hook_preserves_the_original_clock_and_native_action(monkeypatch,mode):
    from humanoid_newton.env.task_env import TaskEnv
    from humanoid_newton.tasks.a26_turn_on_light import a26_turn_on_light as A26
    original=dict(frame_index=12,physics_step=840,sim_time_s=2.1,
                  g1_debug={'last_action':[.1]*29})
    monkeypatch.setattr(TaskEnv,'frame_state',lambda self:original.copy())
    robot=NS(arm_control=mode,planner_yaw=.7,
             held_command=lambda:{'mode':1,'speed':.25},
             motion_frame=lambda:None,motion_length=lambda:0)
    task=object.__new__(A26);task.robot=robot;task.task_state=lambda:{'switch_angle_rad':.15,'light_on':False}
    result=task.frame_state()
    assert all(result[key]==original[key] for key in original)
    assert result.pop('a26_task')=={'switch_angle_rad':.15,'light_on':False}
    if mode=='reference_pd':
        assert result['action_contract']==G1_REFERENCE_PD_CONTRACT
        assert result['planner_command']['mode']==1
    else:
        assert result==original


def test_snapshot_never_commands_and_does_not_alias_the_live_planner():
    held=dict(mode=1,movement=np.array([.1,.2,0.]),facing_yaw=.3,speed=.25,
              height=None,upper_body=[np.arange(17.),np.zeros(17)])
    def forbidden(*args,**kwargs):raise AssertionError('Recording must not send commands')
    robot=NS(arm_control='reference_pd',planner_yaw=.7,held_command=lambda:held,
             motion_frame=lambda:None,motion_length=lambda:0,command=forbidden,
             set_hands=forbidden,set_stance_reference=forbidden)
    result=snapshot_reference_pd_command(robot)
    assert result['action_contract']==G1_REFERENCE_PD_CONTRACT
    assert result['sonic_motion_frame'] is None and result['sonic_motion_phase'] is None
    assert 'coordinate_frame' not in held
    held['movement'][:]=9.;held['upper_body'][0][:]=99.
    assert np.array_equal(result['planner_command']['movement'],[.1,.2,0.])
    assert np.array_equal(result['planner_command']['upper_body'][0],np.arange(17.))


def test_contract_bundle_is_accepted_by_shared_hybrid_reference_copier(tmp_path):
    from humanoid_newton.collect.lerobot_export import _copy_hybrid_references
    ep=tmp_path/'run/episode';ep.mkdir(parents=True)
    write_reference_pd_contract(ep,task_config={'expert':{'frame_fps':30}},
        actuation_schema={'contract':'experimental_canonical_arm_and_stance_reference_pd_with_native_sonic_walking'},
        source_manifest={'seed':0,'files':{'task.py':'originalhash'}})
    root=tmp_path/'export'
    receipt=_copy_hybrid_references(ep,root,0)
    assert receipt['native_policy_action_is_complete'] is False
    dest=root/'sim/references/episode_000000'
    contract=json.loads((dest/'action_contract.json').read_text())
    assert contract['contract']==G1_REFERENCE_PD_CONTRACT
    assert contract['calibrated_trim_profile'] is False
    assert all((dest/name).read_bytes()==(ep/name).read_bytes() for name in contract['additional_reference_files'])
    before=(ep/'action_contract.json').read_bytes()
    with pytest.raises(FileExistsError):
        write_reference_pd_contract(ep,task_config={},actuation_schema={},source_manifest=None)
    assert (ep/'action_contract.json').read_bytes()==before


def test_sidecar_keeps_native_action_and_hybrid_packets_distinct(tmp_path):
    import pyarrow.parquet as pq
    from humanoid_newton.collect.lerobot_export import write_sidecar
    packet={'mode':1,'movement':[.1,0.,0.],'facing_yaw':.2,'speed':.25,'height':None}
    frame=dict(frame_index=0,sim_time_s=0.,physics_step=0,stage='carry',
        base_pose_world=[0.,0.,.78,1.,0.,0.,0.],joint_q_full=[],articulation_q={},object_pose={},
        action_contract=G1_REFERENCE_PD_CONTRACT,planner_command=packet,
        arm_reference_applied={'right_elbow_joint':{'q':.5,'dq':.1}},
        stance_reference_applied=None,inspire_cmd={'right':[0.,0.,0.,0.,0.,0.]},
        g1_debug={'last_action':[1.]*29,'token_state':[.0625]*4})
    target=tmp_path/'sim.parquet'
    write_sidecar(target,[frame],episode_index=0,success=False,stages=['carry'],articulation=[],objects=[])
    table=pq.read_table(target)
    decode=lambda key:json.loads(table['sim.hybrid.'+key+'_json'][0].as_py())
    assert decode('planner_command')==packet
    assert decode('arm_reference_applied')==frame['arm_reference_applied']
    assert decode('g1_debug')['last_action']==[1.]*29
    assert decode('stance_reference_applied') is None
