"""FastWAM's training config with the benchmark's data layout.

The checkout's two-camera task config is loaded and the values below replace the layout-dependent ones: 17 frames at
30 Hz give 16 actions and 5 video frames (every 4th), both cameras are placed side by side (224 x 448), and all actions
are absolute.
"""
from __future__ import annotations

import json
from pathlib import Path

TASK = 'libero_uncond_2cam224_1e-4'


def layout(cameras, state_dim, action_dim):
    def vector(width):
        return [dict(key='default', raw_shape=width, shape=width)]

    processor = 'data.train.processor.'
    return {
        'data.train.shape_meta': dict(
            images=[dict(key=c, raw_shape=[3, 224, 224], shape=[3, 224, 224]) for c in cameras],
            action=vector(action_dim), state=vector(state_dim)),
        'data.train.num_frames': 17, 'data.train.global_sample_stride': 1, 'data.train.action_video_freq_ratio': 4,
        'data.train.video_size': [224, 448], 'data.train.concat_multi_camera': 'horizontal',
        processor + 'action_output_dim': action_dim, processor + 'proprio_output_dim': state_dim,
        processor + 'delta_action_dim_mask': {'default': [False] * action_dim},
        processor + 'action_state_transforms': None, processor + 'use_stepwise_action_norm': False,
        processor + 'norm_default_mode': 'min/max', processor + 'norm_exception_mode': None,
        'model.redirect_common_files': False,
        'model.action_scheduler.train_shift': 1.0, 'model.action_scheduler.infer_shift': 1.0,
    }


def parse(arguments):
    """key=value arguments; a value that is valid JSON is parsed."""
    out = {}
    for argument in arguments:
        key, value = argument.split('=', 1)
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def compose(upstream, fixed, overrides):
    from fastwam.utils.config_resolvers import register_default_resolvers
    from hydra import compose as hydra_compose, initialize_config_dir
    from omegaconf import OmegaConf
    clash = sorted(set(fixed) & set(overrides))
    if clash:
        raise SystemExit(f'fixed by the benchmark data layout: {clash}')
    register_default_resolvers()
    with initialize_config_dir(config_dir=str(Path(upstream).resolve() / 'configs'), version_base='1.3'):
        cfg = hydra_compose(config_name='train', overrides=['task=' + TASK])
    for key, value in {**fixed, **overrides}.items():
        OmegaConf.update(cfg, key, value, merge=False)
    return cfg
