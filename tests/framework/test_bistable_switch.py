"""The passive switch has two stable detents and cannot turn itself on at rest."""
import math
import numpy as np
import pytest
from humanoid_newton.engine.bistable_switch import spring_torque
from humanoid_newton.engine.joint_behaviors import validate_joint_behavior

SPEC=dict(kind='bistable_switch',joint='rocker_hinge',detent_rad=.15,
    stiffness_nm_per_rad=1.5,damping_nm_s_per_rad=.001)


def test_detents_stable_and_middle_unstable():
    for detent in [-.15,.15]:
        assert spring_torque(detent,0,SPEC)==pytest.approx(0)
        assert spring_torque(detent-.001,0,SPEC)>0
        assert spring_torque(detent+.001,0,SPEC)<0
    assert spring_torque(.001,0,SPEC)>0
    assert spring_torque(-.001,0,SPEC)<0


def test_damping_dissipates_energy():
    for q in np.linspace(-.15,.15,11):
        for velocity in [-1.,-.1,.1,1.]:
            assert (spring_torque(q,velocity,SPEC)-spring_torque(q,0,SPEC))*velocity<0


@pytest.mark.parametrize('changes',[dict(detent_rad=0),dict(stiffness_nm_per_rad=-1),
    dict(damping_nm_s_per_rad=-.1),dict(detent_rad=math.nan),dict(joint=''),dict(extra=True)])
def test_invalid_mechanisms_rejected(changes):
    with pytest.raises(ValueError):validate_joint_behavior(dict(SPEC,**changes))


def test_mechanism_does_not_flip_without_an_external_push():
    # Independent small-step dynamics: start in OFF, apply a 4.5 N pad push,
    # then release. This tests the passive law, not native robot success.
    q=.15;velocity=0.;inertia=1.e-6;dt=.00005
    def step(force):
        nonlocal q,velocity
        torque=spring_torque(q,velocity,SPEC)+force*.022
        velocity+=dt*torque/inertia;q+=dt*velocity
    for _ in range(2000):step(0.)
    assert q==pytest.approx(.15)
    for _ in range(150):step(-4.5)
    for _ in range(4000):step(0.)
    assert q==pytest.approx(-.15,abs=.001)
