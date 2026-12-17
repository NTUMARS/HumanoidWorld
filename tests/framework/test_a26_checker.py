import pytest
from humanoid_newton.tasks.a26_checker import A26Checker,Observation


def obs(i,**kwargs):
    values=dict(time_s=i/50,switch_angle_rad=-.07,index_contact=True,unintended_contacts=0,pelvis_z_m=.78,base_speed_mps=.01)
    values.update(kwargs);return Observation(**values)


def test_native_measured_hold():
    checker=A26Checker()
    for i in range(14):assert not checker.update(obs(i))['success']
    assert checker.update(obs(14))['success']


@pytest.mark.parametrize('change',[dict(switch_angle_rad=.07),dict(index_contact=False),dict(unintended_contacts=1),dict(pelvis_z_m=.59),dict(base_speed_mps=.03)])
def test_each_predicate_rejects(change):
    checker=A26Checker()
    for i in range(20):assert not checker.update(obs(i,**change))['success']


def test_missing_frames_do_not_count_as_hold():
    checker=A26Checker()
    for i in range(14):checker.update(obs(i))
    assert not checker.update(obs(30))['success']


def test_brief_violation_restarts_hold():
    checker=A26Checker()
    for i in range(14):checker.update(obs(i))
    checker.update(obs(14,base_speed_mps=.1))
    for i in range(15,29):assert not checker.update(obs(i))['success']
    assert checker.update(obs(29))['success']


def test_invalid_clock_and_measurements_reject():
    checker=A26Checker();checker.update(obs(0))
    with pytest.raises(ValueError):checker.update(obs(0))
    with pytest.raises(ValueError):checker.update(obs(1,switch_angle_rad=float('nan')))
