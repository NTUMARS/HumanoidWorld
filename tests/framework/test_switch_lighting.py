import pytest
from pxr import Usd,UsdLux
from humanoid_newton.rendering.switch_lighting import author_switch_lighting


def test_warmup_and_transition_follow_exact_recorded_frame():
    stage=Usd.Stage.CreateInMemory();stage.SetTimeCodesPerSecond(1.);root='/World/envs/env_0'
    UsdLux.DomeLight.Define(stage,root+'/light')
    lamp=UsdLux.RectLight.Define(stage,root+'/lighting/room_light_01')
    rows=[dict(a26_task=dict(switch_angle_rad=q,light_on=q<=-.06)) for q in [.15,.02,-.10]]
    sequence=[0]*16+[0,1,2];result=author_switch_lighting(stage,rows,sequence)
    assert result['on_frames']==1
    assert [lamp.GetIntensityAttr().Get(t) for t in range(19)]==[0.]*18+[15000.]
    assert [UsdLux.DomeLight(stage.GetPrimAtPath(root+'/light')).GetIntensityAttr().Get(t) for t in range(19)]==[500.]*18+[750.]


def test_software_flag_cannot_fabricate_a_mechanical_switch():
    stage=Usd.Stage.CreateInMemory();stage.SetTimeCodesPerSecond(1.);UsdLux.DomeLight.Define(stage,'/World/envs/env_0/light')
    with pytest.raises(ValueError,match='disagrees'):
        author_switch_lighting(stage,[dict(a26_task=dict(switch_angle_rad=.15,light_on=True))],[0])
