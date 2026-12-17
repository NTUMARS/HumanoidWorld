"""FastWAM adapter for the H2 evaluations (h2_sharpa_policy_server.py --adapter).

Checkpoint: hf://humanoid-benchmark/fastwam <a18-pour-water|a17-unscrew-bottle>/b512/step-004000 (model.pt = the DiT
state dict {mot, proprio_encoder}, training_config.yaml = the resolved FastWAM config, dataset_stats.json = the
min/max normalizer, text_embeddings/ = the T5 cache of the prompt; trained on the cropped-v2 data, head + chest).
Upstream github.com/yuantianyuan01/FastWAM @ 7faa711 in data/hb_models/stacks/FastWAM (.venv, Python 3.11,
torch 2.7.1+cu128; deepspeed left out: training only). Mirrors the checkpoint's own inference adapter
code/ad_fastwam.py (FastWAM.infer_action, the action-only path: first-frame video KV cache + action-expert denoising):

- model: built from the config's `model` section with ``skip_dit_load_from_pretrain=True`` (the Wan2.2 DiT and the
  ActionDiT init are not downloaded here); every mot weight and the proprio encoder then come from model.pt, loaded
  STRICTLY (a missing or unexpected key is an error), so the result equals ad_fastwam's build. The Wan2.2 VAE
  (Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth, frozen in training) is loaded from DIFFSYNTH_MODEL_BASE_PATH; no text encoder;
- image: the processor's val transforms per camera in shape_meta order (head, chest: uint8 -> /255 -> Resize 224 x 224),
  concatenated horizontally (224 x 448), ResizeSmallestSide/CenterCrop (no-op), Normalize(0.5, 0.5) -> [-1, 1];
- state: state78 through processor.action_state_transform and the min/max normalizer;
- text: the cached T5 context of DEFAULT_PROMPT.format(task=prompt), padded rows zeroed, mask all ones (as training);
- infer_action(action_horizon 16, 10 denoising steps = eval_num_inference_steps, text_cfg_scale 1), noise from a CPU
  generator seeded with the request's seed (ad_fastwam fixes 42; ``--adapter-option seed=42`` reproduces that);
  denormalized with the action normalizer. Returns the 16 rows (body_target31 + hands44) and their normalized form.
  a14 v2 (hf a14-unscrew-bulb/b512): action82 = the same 75 + action.planner 7, run through
  h2_policy_planner_eval.py --policy fastwam_v2.
"""
import hashlib
import os
from pathlib import Path
import sys
import time

import numpy as np


class Policy:
    def __init__(self, config, device):
        started = time.monotonic()
        repo = Path(config['repo'])
        os.environ.setdefault('DIFFSYNTH_MODEL_BASE_PATH', config['models'])
        os.environ.setdefault('DIFFSYNTH_SKIP_DOWNLOAD', 'true')
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        if str(repo / 'src') not in sys.path:
            sys.path.insert(0, str(repo / 'src'))
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from fastwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
        from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        self.torch = torch
        folder = Path(config['checkpoint'])
        cfg = OmegaConf.load(folder / 'training_config.yaml')
        data = cfg.data.train
        self.proc = instantiate(data.processor).eval()
        self.proc.set_normalizer_from_stats(load_dataset_stats_from_json(str(folder / 'dataset_stats.json')))
        self.views = tuple(m['key'] for m in self.proc.shape_meta['images'])
        if self.views != ('head', 'chest') or data.concat_multi_camera != 'horizontal':
            raise ValueError(f'expected head + chest side by side, got {self.views} / {data.concat_multi_camera}')
        if len(self.proc.shape_meta['state']) != 1 or len(self.proc.shape_meta['action']) != 1:
            raise ValueError('expected one merged state key and one merged action key')
        self.skey = self.proc.shape_meta['state'][0]['key']
        self.akey = self.proc.shape_meta['action'][0]['key']
        height, width = (int(v) for v in data.video_size)
        self.resize = ResizeSmallestSideAspectPreserving(args={'img_w': width, 'img_h': height})
        self.crop = CenterCrop(args={'img_w': width, 'img_h': height})
        self.norm = Normalize(args={'mean': 0.5, 'std': 0.5})
        self.horizon = int(data.num_frames) - 1
        prompt = DEFAULT_PROMPT.format(task=config['prompt'])
        digest = hashlib.sha256(prompt.encode('utf-8')).hexdigest()
        cache = folder / 'text_embeddings' / f'{digest}.t5_len{int(data.context_len)}.wan22ti2v5b.pt'
        if not cache.exists():
            raise FileNotFoundError(f'no T5 cache for the prompt: {cache}')
        obj = torch.load(cache, map_location='cpu')
        context, mask = obj['context'].clone(), obj['mask'].bool()
        context[~mask] = 0.0
        dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'no': torch.float32}[
            str(cfg.get('mixed_precision', 'bf16')).lower()]
        model_cfg = OmegaConf.merge(cfg.model, {'skip_dit_load_from_pretrain': True, 'action_dit_pretrained_path': None})
        self.model = instantiate(model_cfg, model_dtype=dtype, device=device)
        payload = torch.load(folder / 'model.pt', map_location='cpu', mmap=True, weights_only=False)
        missing, unexpected = self.model.mot.load_state_dict(payload['mot'], strict=False)
        if missing or unexpected:
            raise RuntimeError(f'model.pt mot keys: missing {list(missing)[:5]} unexpected {list(unexpected)[:5]}')
        if self.model.proprio_encoder is None:
            raise RuntimeError('the config has no proprio encoder')
        self.model.proprio_encoder.load_state_dict(payload['proprio_encoder'], strict=True)
        step = payload.get('step')
        del payload
        self.model = self.model.to(device).eval()
        self.device = self.model.device
        self.context = context.to(self.device, dtype=self.model.torch_dtype)
        self.mask = torch.ones_like(mask).to(self.device)
        self.steps = int(config.get('steps') or cfg.eval_num_inference_steps)
        self.fixed_seed = config.get('seed')
        self.Da = int(self.proc.shape_meta['action'][0]['shape'])
        self.info = dict(model='FastWAM', checkpoint=str(folder), step=step, views=list(self.views),
                         action_chunk=self.horizon, action_dim=self.Da, denoising_steps=self.steps,
                         seed='request' if self.fixed_seed is None else int(self.fixed_seed),
                         dtype=str(dtype), path='FastWAM.infer_action (action-only)',
                         vae=os.environ['DIFFSYNTH_MODEL_BASE_PATH'], load_s=round(time.monotonic() - started, 1))

    def image(self, images):
        torch = self.torch
        per = []
        for view in self.views:
            x = torch.from_numpy(np.ascontiguousarray(images[view], np.uint8)).permute(2, 0, 1).unsqueeze(0)
            for transform in self.proc.val_transforms:
                x = transform(x)
            per.append(x)
        return self.norm(self.crop(self.resize(torch.cat(per, dim=-1))))  # [1, 3, 224, 448] in [-1, 1]

    def proprio(self, state):
        torch = self.torch
        batch = {'state': {self.skey: torch.as_tensor(np.asarray(state, np.float32)).unsqueeze(0)}}
        batch = self.proc.normalizer.forward(self.proc.action_state_transform(batch))
        return batch['state'][self.skey]

    def act(self, images, state, past_actions, history_valid, seed):  # noqa: ARG002 - no history input
        torch = self.torch
        image = self.image(images).to(device=self.device, dtype=self.model.torch_dtype)
        seed = int(seed if self.fixed_seed is None else self.fixed_seed) % (2 ** 63)
        with torch.no_grad():
            out = self.model.infer_action(prompt=None, input_image=image, action_horizon=self.horizon,
                                          proprio=self.proprio(state), context=self.context, context_mask=self.mask,
                                          text_cfg_scale=1.0, num_inference_steps=self.steps, seed=seed,
                                          rand_device='cpu', tiled=False)
        raw = out['action']
        raw = (raw.unsqueeze(0) if raw.ndim == 2 else raw).to(dtype=torch.float32, device='cpu')
        action = self.proc.normalizer.normalizers['action'][self.akey].backward(raw).numpy()[0]
        raw = raw.numpy()[0]
        if action.shape != (self.horizon, self.Da) or self.Da not in (75, 82):
            raise ValueError(f'FastWAM returned {action.shape}, expected ({self.horizon}, 75 or 82)')
        return np.asarray(action, np.float32), np.asarray(raw, np.float32)
