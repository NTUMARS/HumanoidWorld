import pytest
from humanoid_newton.rendering.switch_lighting import gaussian_switch_gains


def frame(on):
    return dict(a26_task=dict(switch_angle_rad=-.07 if on else .07,light_on=on))


def test_display_response_never_precedes_physical_switch_and_recovers_scan_exactly():
    rows=[frame(False)]*20+[frame(True)]*8
    gains=gaussian_switch_gains(rows)
    assert gains[:20]==[.35]*20
    assert .35<gains[20]<gains[21]<gains[22]==1.
    assert gains[22:]==[1.]*6


def test_switch_off_response_does_not_overshoot_or_change_earlier_frames():
    gains=gaussian_switch_gains([frame(True)]*5+[frame(False)]*6)
    assert gains[:5]==[1.]*5
    assert 1.>gains[5]>gains[6]>gains[7]==.35
    assert gains[7:]==[.35]*4


def test_brightness_flag_must_match_measured_detent():
    row=frame(False);row['a26_task']['light_on']=True
    with pytest.raises(ValueError,match='mechanical'):
        gaussian_switch_gains([row])


def test_display_gain_keeps_on_pixels_exact_and_black_black():
    import numpy as np
    from humanoid_newton.rendering.switch_lighting import apply_display_light_gain
    rgb=np.array([[[0,0,0],[255,255,255],[130,80,45]]],np.uint8)
    np.testing.assert_array_equal(apply_display_light_gain(rgb,1.),rgb)
    dark=apply_display_light_gain(rgb,.35)
    np.testing.assert_array_equal(dark[0,0],[0,0,0])
    assert np.all(dark[0,1]==160)
    assert np.all(dark[0,2]<rgb[0,2])
