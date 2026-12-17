"""Psi-Zero launch config for the benchmark data.

launch.py registers this module as `psi.config.train.hb_config`, so the checkout's scripts/train.py loads it by name.
It follows the checkout's own SONIC fine-tuning config, with the data augmentation in place of Psi-Zero's:

* state: bias and noise on the leading raw body joints, before normalization;
* images: the native resize and centre crop, then the data augmentation, drawn once for all cameras;
* normalization is Psi-Zero's own (training min / max to [-1, 1], clipped). Read the section about idle hands in
  training/README.md before using it on a one-handed task.

Every width is checked: Psi-Zero would otherwise pad a wrong one with zeros.
"""
# No `from __future__ import annotations`: tyro and pydantic need the real classes, as in the upstream configs.
import math
from typing import Any

import numpy as np
import torch
from psi.config import transform as native
from psi.config import transform_psi0_sonic as sonic
from psi.config.config import LaunchConfig
from psi.config.data_lerobot import LerobotDataConfig
from psi.config.model_psi0 import Psi0ModelConfig
from psi.config.transform import DataTransform
from pydantic import model_validator
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor, to_pil_image
from typing_extensions import Self

from evaluation.augmentation import transforms
from training.common.augment import worker_rng
from training.common.run import current

BIAS, NOISE = math.radians(2.0), math.radians(0.25)  # the constants of transforms.perturb_joints


class HbRepackTransform(sonic.SonicRepackTransform):
    hb_body_dims: int = 29  # leading joint angles of the state: G1 29, H2 31 (with the head)

    def __call__(self, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        out = super().__call__(data, **kwargs)
        if out['states'].shape[-1] != self.pad_state_dim or out['actions'].shape[-1] != self.pad_action_dim \
                or not np.all(out['actions_mask']):
            raise ValueError(f'state {out["states"].shape} / action {out["actions"].shape} do not have the configured '
                             f'widths {self.pad_state_dim} / {self.pad_action_dim}')
        if not kwargs.get('no_aug', False):
            # transforms.perturb_joints with the noise drawn before the bias (the order our checkpoints were trained in)
            rng, joints = worker_rng(current()['aug_seed']), out['states'][..., :self.hb_body_dims]
            noise = np.clip(rng.normal(0.0, NOISE, size=joints.shape), -3 * NOISE, 3 * NOISE)
            joints[...] = (joints + rng.uniform(-BIAS, BIAS, size=self.hb_body_dims) + noise).astype(np.float32)
        return out


class HbModelTransform(native.Psi0ModelTransform):
    def __call__(self, data: dict[str, Any], vlm_processor=None, no_aug=False, **kwargs) -> dict[str, Any]:
        if not no_aug:
            geometry = v2.Compose([self.resize(), self.center_crop()])
            images = [pil_to_tensor(geometry(image)) for image in data['observations']]
            x, _ = transforms.augment(torch.stack(images).float().div(255.0)[None], worker_rng(current()['aug_seed']))
            x = (x[0] * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)
            data = dict(data, observations=[to_pil_image(image) for image in x])
        # the images already have the model's input size, so the native resize and crop change nothing
        return super().__call__(data, vlm_processor=vlm_processor, no_aug=True, **kwargs)


class HbDataTransform(DataTransform):
    repack: HbRepackTransform
    field: sonic.SonicActionStateTransform
    model: HbModelTransform


class HbDataConfig(LerobotDataConfig):
    transform: HbDataTransform  # the annotation decides which command line options exist
    num_workers: int | None = None
    prefetch_factor: int | None = None


class DynamicLaunchConfig(LaunchConfig):  # the class name scripts/train.py looks for
    data: HbDataConfig
    model: Psi0ModelConfig

    @model_validator(mode='after')
    def check(self, __context: Any) -> Self:
        repack, field, transform = self.data.transform.repack, self.data.transform.field, self.data.transform.model
        model = self.model
        assert repack.pad_action_dim == field.pad_action_dim == model.action_dim
        assert repack.pad_state_dim == field.pad_state_dim == model.odim
        assert repack.action_chunk_size == model.action_chunk_size
        assert model.vlm_layer_indices is None or model.num_blocks == len(model.vlm_layer_indices)
        assert field.normalize_state, 'the state must be normalized'
        for name, values, width in (('action', field.action_min, model.action_dim),
                                    ('state', field.state_min, model.odim)):
            assert values is not None and len(values) == width, f'{name} statistics of {field.stat_path}'
        assert not (transform.img_aug or transform.view_aug or transform.adaptive_resize), \
            'native image augmentation must be off'
        assert repack.state_temporal_jitter == 0 and repack.num_past_frames == 0 and field.state_noise_std == 0.0
        assert 0 <= repack.hb_body_dims <= model.odim
        return self
