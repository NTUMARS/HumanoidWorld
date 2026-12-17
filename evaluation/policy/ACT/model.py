"""ACT (action chunking with transformers) baseline of the Humanoid Benchmark (evaluation/baselines, ported from
DextraVerse's IL core): one checkpoint of evaluation/baselines/train.py with the g1_sonic_dfx6 contract, served by
the shared adapter evaluation/baselines/adapters.py (current ego_view + chest frames and state44 -> 16 rows of
action76).
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # evaluation/: the baselines package
from baselines.adapters import make_model  # noqa: E402

BaselineACT = make_model('act')


def Model(cfg):
    if cfg['config'].get('psi_basket_release'):
        return BasketReleaseACT(cfg)
    return BaselineACT(cfg)


class BasketReleaseACT:
    def __init__(self, cfg):
        import torch
        from safetensors.torch import load_model
        from torchvision.transforms import v2

        sys.path.insert(0, str(Path(cfg['config']['psi_source']).resolve()))
        from act.models.act import ACTConfig, ACTPolicy

        root = Path(cfg['checkpoint_path'])
        protocol = json.loads((root/'protocol.json').read_text())
        config = json.loads((root/'run_config.json').read_text())
        transforms = config['data']['transform']
        image, field = transforms['model'], transforms['field']
        if field['action_norm_type'] != 'bounds' or field['use_norm_mask'] or not field['normalize_state']:
            raise ValueError('Expected ACT bounds normalization for all action and state channels')
        self.views = [name.removeprefix('observation.images.') for name in transforms['repack']['image_keys']]
        self.transform = v2.Compose([
            v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
            v2.Resize(image['resize']['size'], interpolation=v2.InterpolationMode.NEAREST),
            v2.CenterCrop(image['center_crop']['size']), v2.Normalize(**image['normalize']),
        ])
        self.state_min = np.asarray(field['state_min'], np.float32)
        state_max = np.asarray(field['state_max'], np.float32)
        state_span = state_max - self.state_min
        self.state_live = abs(state_span) >= 1e-4*(abs(state_max)+abs(self.state_min)+1e-8)
        self.state_span = np.where(self.state_live, state_span, 1.)
        self.action_min = np.asarray(field['action_min'], np.float32)
        self.action_span = np.asarray(field['action_max'], np.float32) - self.action_min
        if self.state_min.shape != (44,) or self.action_min.shape != (76,):
            raise ValueError('ACT checkpoint does not use state44 and action76')

        self.torch, self.device = torch, cfg['device']
        # The checkpoint already contains every ResNet parameter.
        model = ACTPolicy(ACTConfig(**config['model'], pretrained_backbone_weights=None))
        load_model(model, str(root/'model.safetensors'), strict=True)
        self.model = model.eval().to(self.device)
        self.info = dict(checkpoint_step=protocol['global_step'], action_horizon=protocol['chunk'],
                         state_dim=44, action_dim=76, training_data=protocol['training_data'])

    def get_action(self, obs):
        torch = self.torch
        state = np.where(self.state_live, (obs['state']-self.state_min)/self.state_span*2.-1., 0.)
        images = torch.stack([self.transform(obs['images'][view].copy()) for view in self.views])
        batch = {'observation.state': torch.as_tensor(np.clip(state, -1., 1.), device=self.device)[None],
                 'observation.images': images[None].to(self.device)}
        with torch.inference_mode():
            action = self.model.predict_action(batch)[0].float().cpu().numpy()
        return .5*(action+1.)*self.action_span+self.action_min
