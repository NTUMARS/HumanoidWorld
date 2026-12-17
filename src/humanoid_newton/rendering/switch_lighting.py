"""Recorded mechanical switch state drives USD lights on the identical frame clock."""
import math
from pxr import Sdf,UsdLux


def author_switch_lighting(stage,frames,sequence,*,threshold_rad=-.06,ambient_intensity=500.,ambient_on_intensity=750.,on_intensity=15000.,root='/World/envs/env_0'):
    if stage.GetTimeCodesPerSecond()!=1.:raise ValueError('Mechanical light samples require the renderer one-second time-code clock')
    states=[]
    for row in frames:
        state=row['a26_task'];angle=float(state['switch_angle_rad'])
        if not math.isfinite(angle) or type(state['light_on']) is not bool or state['light_on']!=(angle<=threshold_rad):
            raise ValueError('Recorded light state disagrees with measured mechanical switch')
        states.append(state['light_on'])
    dome=UsdLux.DomeLight(stage.GetPrimAtPath(root+'/light'))
    # The scan's colours already contain baked static shading. This ambient
    # estimate stands for unmeasured room interreflection, not a recovered lux model.
    for time,k in enumerate(sequence):
        if not 0<=k<len(states):raise ValueError('Light animation references a missing source frame')
        dome.CreateIntensityAttr().Set(ambient_on_intensity if states[k] else ambient_intensity,time)
    lamps=[]
    for prim in stage.Traverse():
        if prim.GetTypeName()=='RectLight' and '/lighting/room_light_' in str(prim.GetPath()):lamps.append(prim)
        if prim.GetTypeName()=='Mesh' and 'gaussian_background' in str(prim.GetPath()):
            prim.CreateAttribute('primvars:doNotCastShadows',Sdf.ValueTypeNames.Bool).Set(True)
    for prim in lamps:
        lamp=UsdLux.RectLight(prim)
        for time,k in enumerate(sequence):
            if not 0<=k<len(states):raise ValueError('Light animation references a missing source frame')
            intensity=on_intensity if states[k] and not str(prim.GetPath()).endswith('_00') else 0.
            lamp.GetIntensityAttr().Set(intensity,time)
    return dict(frames=len(frames),time_samples=len(sequence),on_frames=sum(states),lights=len(lamps),
        ambient_off=ambient_intensity,ambient_on=ambient_on_intensity,lamp_on=on_intensity,
        scope='Recorded switch state; unchanged source vertex colours; uncalibrated scan-mesh lighting approximation')


def gaussian_switch_gains(frames,*,fps=30,off_gain=.35,response_s=.10,threshold_rad=-.06):
    """Display-only brightness response after the recorded mechanical detent.

    Scan radiance contains baked light. These scalar gains are an explicitly
    approximate switch effect, not recovered surface reflectance or photometry.
    The ON state converges to the unchanged source appearance, never brighter.
    """
    if not math.isfinite(off_gain) or not 0.<off_gain<1.:
        raise ValueError('Gaussian OFF gain must be finite and between zero and one')
    if fps<=0 or not math.isfinite(response_s) or response_s<0.:
        raise ValueError('A finite nonnegative response and positive FPS are required')
    steps=max(1,math.ceil(response_s*fps));gains=[];previous=None;start=0;initial=off_gain
    for i,frame in enumerate(frames):
        state=frame['a26_task'];on=state['light_on'];angle=float(state['switch_angle_rad'])
        if type(on) is not bool or not math.isfinite(angle) or on!=(angle<=threshold_rad):
            raise ValueError('Gaussian light effect disagrees with the recorded mechanical switch')
        target=1. if on else off_gain
        if previous is None:
            initial=target;start=i
        elif on!=previous:
            initial=gains[-1];start=i
        u=min(1.,(i-start+1)/steps);u=u*u*(3.-2.*u)
        gains.append(initial+(target-initial)*u);previous=on
    return gains


def apply_display_light_gain(image,gain):
    """Approximate display exposure in linear RGB, with exact ON pixels.

    This never changes Gaussian fields or scan files. It intentionally dims
    the complete camera image; direct mesh lighting is authored separately.
    """
    import numpy as np
    if not math.isfinite(gain) or not 0.<gain<=1.:
        raise ValueError('Display gain must be finite and in (0,1]')
    image=np.asarray(image)
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Expected an RGB uint8 image')
    if gain==1.:return image.copy()
    rgb=image.astype(np.float32)/255.
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)*gain
    encoded=np.where(linear<=.0031308,12.92*linear,1.055*linear**(1./2.4)-.055)
    return np.clip(np.rint(encoded*255.),0.,255.).astype(np.uint8)
