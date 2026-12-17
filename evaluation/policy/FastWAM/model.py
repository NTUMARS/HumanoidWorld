"""G1 FastWAM inference for the checkpoints of humanoid-benchmark/fastwam and of training/train.py.

The network is built from the checkpoint's own training_config.yaml with the pinned upstream code. Only the Wan2.2 VAE
is loaded from the base model: model.pt holds the video and action experts, text_embeddings/ the encoded instruction.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CAMERAS = ('ego_view', 'chest')
ROWS, WIDTH, STATE, TOKEN = 16, 76, 44, 64
VAE = 'Wan2.2_VAE.pth'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_metadata(cfg, protocol, data):
    """Check the checkpoint's record and its training configuration (`data.train`) before loading weights. Newer
    records omit some of these fields, and a checkpoint of training/train.py has no protocol.json at all."""
    expected = dict(task_dir=cfg.get('task_dir'), global_step=cfg.get('global_step'), state_dim=STATE,
                    action_dim=WIDTH, cameras=list(CAMERAS))
    for key, value in expected.items():
        require(value is None or protocol.get(key, value) == value,
                f'Unexpected FastWAM {key}: {protocol.get(key)!r}, expected {value!r}')
    require(cfg['task'].strip() == cfg['instruction'].strip(),
            f"Task text differs from the FastWAM checkpoint for {cfg['task_id']}")
    shape, processor = data['shape_meta'], data['processor']
    require([x['key'] for x in shape['images']] == list(CAMERAS) and data['concat_multi_camera'] == 'horizontal'
            and [x['shape'] for x in shape['state']] == [STATE] and [x['shape'] for x in shape['action']] == [WIDTH]
            and data['num_frames'] == ROWS + 1 and list(data['video_size']) == [224, 448]
            and processor['norm_default_mode'] == 'min/max' and not processor['use_stepwise_action_norm'],
            'Unsupported training_config.yaml, expected the two-camera G1 recipe')


def first_file(*paths):
    """The published name of a file, else the one written by training/train.py."""
    found = next((path for path in paths if path.is_file()), None)
    require(found is not None, f'Missing {" or ".join(map(str, paths))}')
    return found


def narrow_dims(low, high, span):
    """State values that moved by less than `span` in the training data (an idle hand, for example)."""
    return np.flatnonzero(np.asarray(high, np.float64) - np.asarray(low, np.float64) < span)


class Model:
    history_length = 1
    video_frames = 0
    image_inputs = 'current'

    def __init__(self, cfg):
        checkpoint = Path(cfg['checkpoint_path'])
        options = cfg['config']
        source, vae = ROOT/options['fastwam_src'], ROOT/options['vae_dir']
        require((vae/VAE).is_file(), f'Missing {vae/VAE}')
        if source.is_dir():
            sys.path.insert(0, str(source))
        os.environ.update(DIFFSYNTH_SKIP_DOWNLOAD='true', HF_HUB_OFFLINE='1')
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        import fastwam
        from fastwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
        from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from fastwam.runtime import create_fastwam

        if source.is_dir():
            require(Path(fastwam.__file__).resolve().is_relative_to(source.resolve()), 'Unexpected FastWAM source')
        self.torch = torch
        conf = OmegaConf.load(first_file(checkpoint/'training_config.yaml', checkpoint/'config.yaml'))
        data = conf.data.train
        record = checkpoint/'protocol.json'
        protocol = json.loads(record.read_text(encoding='utf-8')) if record.is_file() else {}
        validate_metadata(cfg, protocol, OmegaConf.to_container(data, resolve=True))

        self.processor = instantiate(data.processor).eval()
        self.processor.set_normalizer_from_stats(
            load_dataset_stats_from_json(str(checkpoint/'dataset_stats.json')))
        normalizers = self.processor.normalizer.normalizers
        self.state_key, self.action_key = (self.processor.shape_meta[x][0]['key'] for x in ('state', 'action'))
        self.denormalize = normalizers['action'][self.action_key].backward
        height, width = data.video_size
        self.image_steps = [ResizeSmallestSideAspectPreserving(args=dict(img_w=width, img_h=height)),
                            CenterCrop(args=dict(img_w=width, img_h=height)), Normalize(args=dict(mean=.5, std=.5))]

        # Deployment option: hold the state values that hardly moved in training at the centre of their range.
        # The measured values of an idle hand are never exactly the training ones, see training/README.md "Idle hands".
        span = options.get('state_mask_span')
        stats = normalizers['state'][self.state_key].get_stats()
        self.masked = [] if span is None else narrow_dims(*(torch.as_tensor(stats[k]).reshape(-1).tolist()
                                                            for k in ('min', 'max')), float(span)).tolist()

        prompt = DEFAULT_PROMPT.format(task=cfg['instruction'].strip())
        name = f'{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len{int(data.context_len)}.wan22ti2v5b.pt'
        text = torch.load(first_file(checkpoint/'text_embeddings'/name, Path(data.text_embedding_cache_dir)/name),
                          map_location='cpu', weights_only=True)
        context, valid = text['context'].clone(), text['mask'].bool()
        context[~valid] = 0.  # as in training: the padding is zeroed, not masked
        self.context, self.context_mask = context, torch.ones_like(valid)

        network = OmegaConf.to_container(conf.model, resolve=True)
        network.update(model_id=str(vae.resolve()), load_text_encoder=False, action_dit_pretrained_path=None,
                       skip_dit_load_from_pretrain=True, redirect_common_files=False)
        accepted = inspect.signature(create_fastwam).parameters
        net = create_fastwam(**{k: v for k, v in network.items() if k in accepted}, model_dtype=torch.bfloat16,
                             device=cfg['device'])
        own = sorted((checkpoint/'checkpoints/weights').glob('step_*.pt'))  # the last save of training/train.py
        weights = torch.load(first_file(checkpoint/'model.pt', *own[-1:]), map_location='cpu', weights_only=True,
                             mmap=True)
        net.mot.load_state_dict(weights['mot'], strict=True)
        net.proprio_encoder.load_state_dict(weights['proprio_encoder'], strict=True)
        del weights
        self.net = net.to(cfg['device']).eval()
        self.sampling_steps = int(conf.eval_num_inference_steps)
        self.info = dict(variant='fastwam', image_inputs=self.image_inputs, checkpoint_step=protocol.get('global_step'),
                         training_data=protocol.get('training_data') or protocol.get('data'), prompt=prompt, device=str(cfg['device']),
                         action_rows=ROWS, execution_steps=ROWS, sampling_steps=self.sampling_steps,
                         state_mask=dict(span=span, dims=self.masked), fastwam_source=str(fastwam.__file__),
                         versions=dict(torch=torch.__version__))

    def get_action(self, obs):
        torch = self.torch
        views = [np.asarray(obs['images'][view]) for view in CAMERAS]
        require(all(v.dtype == np.uint8 and v.shape == (480, 640, 3) for v in views),
                'Expected raw 480x640x3 uint8 RGB views')
        state = np.asarray(obs['state'], np.float32)
        require(state.shape == (STATE,) and np.isfinite(state).all(), 'Expected a finite G1 state44')

        frames = []
        for view in views:
            frame = torch.from_numpy(np.ascontiguousarray(view)).permute(2, 0, 1)[None]
            for step in self.processor.val_transforms:
                frame = step(frame)
            frames.append(frame)
        image = torch.cat(frames, dim=-1)  # ego view left, chest right
        for step in self.image_steps:
            image = step(image)
        batch = self.processor.action_state_transform(dict(state={self.state_key: torch.from_numpy(state)[None]}))
        proprio = self.processor.normalizer.forward(batch)['state'][self.state_key].clone()
        proprio[..., self.masked] = 0.
        with torch.inference_mode():
            out = self.net.infer_action(prompt=None, input_image=image.to(self.net.device, self.net.torch_dtype),
                                        action_horizon=ROWS, proprio=proprio, context=self.context,
                                        context_mask=self.context_mask, text_cfg_scale=1.,
                                        num_inference_steps=self.sampling_steps, seed=int(obs['seed']),
                                        rand_device='cpu', tiled=False)['action']
        action = self.denormalize(out.float().cpu().reshape(1, ROWS, WIDTH)).numpy()[0]
        action[:, TOKEN:] = np.clip(action[:, TOKEN:], 0., 1.)  # the physical range of the hand command
        require(np.isfinite(action).all(), 'Expected 16 finite G1 action76 rows')
        return dict(action=action, execution_steps=ROWS, sampling_steps=self.sampling_steps)
