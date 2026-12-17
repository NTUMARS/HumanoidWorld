"""Image-domain evaluation conditions on the policy's camera frames (A10 generalization, A4-A6).

Applied to each rendered ``uint8`` RGB view after the renderer and before the policy sees it (and
before the frame is written to the evaluation video). Order: midtone lift, RGB gain, exposure, blur, noise.
An absent or empty spec returns the frame unchanged (the same array object).

Spec (all keys optional)::

    {"midtone_lift": {"gain": 0.68, "toe": 0.12},  # x * (1 + gain*Y/(Y+toe)*(1-Y)^2), Y = Rec.709 luma
     "rgb_gain": [0.72, 0.92, 1.28],   # multiply display-referred (sRGB-encoded) values, then clip
     "exposure_ev": 1.0,               # scale linear light by 2**ev in linearised sRGB, then clip
     "blur_sigma_px": 2.5,             # isotropic Gaussian blur per channel
     "noise_sigma": 18.0,              # additive Gaussian noise, in 0-255 units, per pixel and channel
     "noise_seed": 0}                  # noise RNG = f(noise_seed, episode seed, frame, view)

Noise is reproducible: the same (spec, episode seed, frame, view) gives the same noise.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

_KEYS = {'midtone_lift', 'rgb_gain', 'exposure_ev', 'blur_sigma_px', 'noise_sigma', 'noise_seed', 'note'}


def validate_image_conditions(spec):
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) - _KEYS:
        raise ValueError(f'image conditions take {sorted(_KEYS)}: {spec}')
    gain = spec.get('rgb_gain', [1., 1., 1.])
    if (not isinstance(gain, list) or len(gain) != 3
            or not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in gain)):
        raise ValueError('rgb_gain must be three non-negative numbers')
    for key in ('exposure_ev', 'blur_sigma_px', 'noise_sigma'):
        value = spec.get(key, 0.)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{key} must be a finite number')
        if key != 'exposure_ev' and value < 0:
            raise ValueError(f'{key} must be non-negative')
    lift = spec.get('midtone_lift')
    if lift is not None and not (isinstance(lift, dict) and set(lift) == {'gain', 'toe'}
                                 and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in lift.values())
                                 and lift['toe'] > 0):
        raise ValueError(f'midtone_lift takes gain >= 0 and toe > 0: {lift}')
    if type(spec.get('noise_seed', 0)) is not int:
        raise ValueError('noise_seed must be an integer')
    return spec


def _srgb_to_linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def _linear_to_srgb(x):
    return np.where(x <= .0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 0.), 1. / 2.4) - .055)


def _rng(spec, seed, frame, view):
    key = f"a10_image_conditions/v1/{spec.get('noise_seed', 0)}/{seed}/{frame}/{view}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))


def apply_image_conditions(image, spec, *, seed=0, frame=0, view=''):
    """One HxWx3 uint8 RGB frame -> transformed HxWx3 uint8 RGB frame."""
    if not spec:
        return image
    x = np.asarray(image, np.float32) / 255.
    lift = spec.get('midtone_lift')
    if lift:
        # The camera's fixed tone response, first (task A29's black-marble replay, approved_reference.image_response:
        # gain 0.68, toe 0.12): a luminance-driven midtone lift with a gradual toe.
        y = x @ np.asarray([.2126, .7152, .0722], np.float32)
        x = np.clip(x * (1. + lift['gain'] * y / (y + lift['toe']) * (1. - y)**2)[..., None], 0., 1.)
    gain = spec.get('rgb_gain')
    if gain is not None and list(gain) != [1., 1., 1.]:
        x = np.clip(x * np.asarray(gain, np.float32), 0., 1.)
    ev = float(spec.get('exposure_ev', 0.) or 0.)
    if ev:
        x = np.clip(_linear_to_srgb(_srgb_to_linear(x) * 2. ** ev), 0., 1.).astype(np.float32)
    sigma = float(spec.get('blur_sigma_px', 0.) or 0.)
    if sigma > 0:
        from scipy.ndimage import gaussian_filter
        x = gaussian_filter(x, sigma=(sigma, sigma, 0.), mode='nearest')
    noise = float(spec.get('noise_sigma', 0.) or 0.)
    if noise > 0:
        x = x + _rng(spec, seed, frame, view).normal(0., noise / 255., size=x.shape).astype(np.float32)
    return np.clip(np.rint(x * 255.), 0, 255).astype(np.uint8)
