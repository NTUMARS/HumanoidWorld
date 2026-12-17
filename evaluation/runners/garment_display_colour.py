"""Per-garment colour calibration of the scanned garment splats (display only; physics untouched).

HB_GARMENT_COLOUR (JSON, default unset = no change), e.g. '{"GreenLinen": {"hue_deg": 32, "sat": 0.7}}': each listed
garment's splat colours (the degree-0 spherical-harmonics term of /World/EKRAR/<name>/ScanFrame/Gaussians in the
garment display USD) are turned by hue_deg in HSV and their saturation scaled by sat (value kept), in memory on the
opened stage, before the renderers copy the splats. Why: in the real head and chest feeds of the B7 green task
the green shirt is a pale mint (hue about 165 deg, saturation 0.16), the sim's
render under the same real-look LUT a yellower, stronger green (133 deg, 0.23); the scan's baked colour, like
soft_volume_splats' display.colour_gain, is calibrated to the real object's look in its room."""
import colorsys
import json
import os

import numpy as np

SH_C0 = 0.28209479177387814


def settings():
    raw = os.environ.get('HB_GARMENT_COLOUR', '').strip()
    return json.loads(raw) if raw else {}


def apply(stage, config=None):
    """Recolour the listed garments' splats on `stage` (the opened garment display USD); returns what it changed."""
    config = settings() if config is None else config
    done = {}
    for name, c in config.items():
        prim = stage.GetPrimAtPath(f'/World/EKRAR/{name}/ScanFrame/Gaussians')
        if not prim or not prim.IsValid():
            continue
        attr = prim.GetAttribute('radiance:sphericalHarmonicsCoefficients')
        degree = prim.GetAttribute('radiance:sphericalHarmonicsDegree')
        bands = (int(degree.Get())+1)**2 if degree and degree.Get() is not None else 1
        sh = np.asarray(attr.Get(), np.float64).reshape(-1, bands, 3)
        rgb = np.clip(.5+SH_C0*sh[:, 0], 0., 1.)
        hsv = np.array([colorsys.rgb_to_hsv(*p) for p in rgb])
        # drop_white_top_m hides near-white splats (saturation < drop_white_sat, value > drop_white_val, source colour)
        # within that distance of the scan's top (the hook and stand captured with the garment); min_opacity hides the
        # faint haze splats. Hidden = opacity 0 in both opacity arrays; positions and bindings unchanged. white_recolor:
        # the white ones are recoloured to the garment's colour instead of hidden.
        hide = np.zeros(len(sh), bool)
        if c.get('drop_white_top_m'):
            z = np.asarray(prim.GetAttribute('positions').Get(), np.float64)[:, 2]
            hide |= ((hsv[:, 1] < float(c.get('drop_white_sat', .15))) & (hsv[:, 2] > float(c.get('drop_white_val', .7)))
                     & (z.max()-z < float(c['drop_white_top_m'])))
        if c.get('drop_dark_val'):  # faint dark floaters (scan haze: dark speckle above the collar, round the hand)
            op_ = np.asarray(prim.GetAttribute('opacities').Get(), np.float64)
            dark_ = (hsv[:, 2] < float(c['drop_dark_val'])) & (op_ < float(c.get('drop_dark_max_opacity', .35)))
        else:
            dark_ = np.zeros(len(sh), bool)
        if c.get('min_opacity'):
            hide |= np.asarray(prim.GetAttribute('opacities').Get(), np.float64) < float(c['min_opacity'])
        if c.get('white_recolor') and hide.any():
            # instead of hiding them, the white splats take the garment's own colour (median hue and saturation of the
            # other splats, value capped at their median): the collar keeps its density without the hanger's white
            rest_ = ~hide
            hsv[hide, 0] = np.median(hsv[rest_, 0]); hsv[hide, 1] = np.median(hsv[rest_, 1])
            hsv[hide, 2] = np.minimum(hsv[hide, 2], np.median(hsv[rest_, 2]))
            c = dict(c, recoloured=int(hide.sum()))
            hide = np.zeros(len(sh), bool)
        if c.get('dark_recolor_val'):  # the scan's dark haze splats (value under this, 2-4 % of GreenLinen's,
            # opacity 0.1-0.2, all over the garment) showed as dark grey specks once the hand crumpled it; they take the
            # garment's median hue and saturation at 0.8 of its median value (fold shading kept), positions untouched
            dk_ = hsv[:, 2] < float(c['dark_recolor_val'])
            if dk_.any():
                rest_ = ~dk_
                hsv[dk_, 0] = np.median(hsv[rest_, 0]); hsv[dk_, 1] = np.median(hsv[rest_, 1])
                hsv[dk_, 2] = .8*np.median(hsv[rest_, 2])
                c = dict(c, dark_recoloured=int(dk_.sum()))
        if dark_.any():  # hidden, not recoloured (white_recolor above recolours only the white ones)
            hide |= dark_
            c = dict(c, dark_hidden=int(dark_.sum()))
        if c.get('top_opacity_gain'):  # the clamp-gathered sparse top, a see-through veil once lifted
            zt_ = np.asarray(prim.GetAttribute('positions').Get(), np.float64)[:, 2]
            top_ = zt_.max()-zt_ < float(c.get('top_opacity_m', .25))
            for an in ('opacities', 'cloth:displayOpacity'):
                a_ = prim.GetAttribute(an)
                if a_ and a_.Get() is not None:
                    v_ = np.asarray(a_.Get(), np.float32).copy()
                    v_[top_] = np.minimum(1., v_[top_]*float(c['top_opacity_gain']))
                    a_.Set(type(a_.Get()).FromNumpy(v_))
            c = dict(c, top_boosted=int(top_.sum()))
        if c.get('top_scale_gain'):  # the lifted top spreads under rigid fit cells, see-through veil
            zs_ = np.asarray(prim.GetAttribute('positions').Get(), np.float64)[:, 2]
            ts_ = zs_.max()-zs_ < float(c.get('top_scale_m', .25))
            a_ = prim.GetAttribute('scales')
            v_ = np.asarray(a_.Get(), np.float32).copy()
            v_[ts_] *= float(c['top_scale_gain'])
            a_.Set(type(a_.Get()).FromNumpy(v_))
            c = dict(c, top_scaled=int(ts_.sum()))
        if c.get('top_thicken_ratio'):  # flat discs edge-on in the gathered lifted top
            zk_ = np.asarray(prim.GetAttribute('positions').Get(), np.float64)[:, 2]
            tk_ = zk_.max()-zk_ < float(c.get('top_thicken_m', .3))
            a_ = prim.GetAttribute('scales')
            v_ = np.asarray(a_.Get(), np.float32).copy()
            lo_ = v_[tk_].max(1)*float(c['top_thicken_ratio'])
            v_[tk_] = np.maximum(v_[tk_], lo_[:, None])
            a_.Set(type(a_.Get()).FromNumpy(v_))
            c = dict(c, top_thickened=int(tk_.sum()))
        if c.get('show_only_hidden'):  # debug: only the splats the rules above would hide stay visible
            hide = ~hide
        if hide.any():
            for an in ('opacities', 'cloth:displayOpacity'):
                a_ = prim.GetAttribute(an)
                if a_ and a_.Get() is not None:
                    v_ = np.asarray(a_.Get(), np.float32).copy()
                    v_[hide] = 0.
                    a_.Set(type(a_.Get()).FromNumpy(v_))
            c = dict(c, hidden=int(hide.sum()))
        # val_contrast / sat_contrast: the scan's baked shading (dark folds, the garment's inside and back, from its hanging capture) pulled towards the median
        # value / saturation by these factors. Crumpled by the hand, those dark splats came to the front and swapped
        # between layers from frame to frame; real cloth has one colour on both sides and its shading comes from the
        # light. Unset: unchanged.
        if c.get('val_contrast') is not None:
            m_ = np.median(hsv[:, 2]); hsv[:, 2] = m_+(hsv[:, 2]-m_)*float(c['val_contrast'])
        if c.get('sat_contrast') is not None:
            m_ = np.median(hsv[:, 1]); hsv[:, 1] = np.clip(m_+(hsv[:, 1]-m_)*float(c['sat_contrast']), 0., 1.)
        hsv[:, 0] = (hsv[:, 0]+float(c.get('hue_deg', 0.))/360.) % 1.
        hsv[:, 1] = np.clip(hsv[:, 1]*float(c.get('sat', 1.)), 0., 1.)
        hsv[:, 2] = np.clip(hsv[:, 2]*float(c.get('val', 1.)), 0., 1.)
        out = np.array([colorsys.hsv_to_rgb(*p) for p in hsv])
        sh[:, 0] = (out-.5)/SH_C0
        attr.Set(type(attr.Get()).FromNumpy(sh.reshape(-1, 3).astype(np.float32)))
        done[name] = dict(c, splats=len(sh))
    if done:
        print(f'garment display colour: {done}', flush=True)
    return done
