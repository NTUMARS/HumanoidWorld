"""G1 Psi-Zero inference, ported from Humanoid_benchmark d258fd71 evaluation/policy/PSI0.

The checkpoint contains the VLM weights and the action expert. Its tokenizer
and processor come from the matching post-trained Psi0 configuration.
"""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CAMERAS = ('ego_view', 'chest')
ROWS, WIDTH, STATE = 30, 76, 44
IMAGE_HW = [270, 480]
PROTOCOL = dict(state_dim=STATE, action_dim=WIDTH,
                cameras=['observation.images.' + view for view in CAMERAS])
VLM = 'postpre.sonic1.1.unifolm.2609181726.40k'
FILES = ('model.safetensors', 'clip_pooled_cache.pt', 'run_config.json', 'dataset_statistics.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_metadata(cfg, protocol, run, stats):
    """Check both generations of the published G1 protocol before loading weights."""
    expected = dict(PROTOCOL, task_dir=cfg['task_dir'], global_step=cfg['global_step'])
    for key, value in expected.items():
        require(protocol.get(key) == value, f'Unexpected Psi0 {key}: {protocol.get(key)!r}, expected {value!r}')
    require(cfg['task'].strip().lower() == cfg['instruction'].strip().lower(),
            f"Task text differs from the Psi0 checkpoint for {cfg['task_id']}")
    model = run['model']
    transform = run['data']['transform']
    repack, field, images = (transform[key] for key in ('repack', 'field', 'model'))
    require(repack['image_keys'] == PROTOCOL['cameras'] and repack['state_keys'] == ['observation.hb44']
            and repack['action_keys'] == ['action.hb76'] and repack['num_past_frames'] == 0
            and repack['action_chunk_size'] == model['action_chunk_size'] == ROWS
            and model['action_dim'] == WIDTH and model['odim'] == STATE and model['observation_horizon'] == 1
            and 1 <= model['action_exec_horizon'] <= ROWS and model['noise_scheduler'] == 'flow'
            and model['train_diffusion_steps'] == 1000 and model['eval_diffusion_steps'] == 10
            and model['pooled_text_encoder'] == 'clip' and model['pooled_cache_path'] == 'clip_pooled_cache.pt'
            and Path(model['model_name_or_path']).name == VLM and not model['rtc'] and not model['use_dit']
            and images['resize']['size'] == images['center_crop']['size'] == IMAGE_HW
            and not images['img_aug'] and not images['view_aug'] and not images['adaptive_resize']
            and field['action_norm_type'] == 'bounds' and field['normalize_state'] and not field['use_norm_mask'],
            'Unsupported Psi0 run_config.json, expected the two-camera G1 flow recipe')
    for name, key, width in [('state', 'observation.hb44', STATE), ('action', 'action.hb76', WIDTH)]:
        for side in ('min', 'max'):
            bounds = np.asarray(field[f'{name}_{side}'], dtype=np.float32)
            measured = np.asarray(stats[key][side], dtype=np.float32)
            require(bounds.shape == measured.shape == (width,) and np.isfinite(bounds).all()
                    and np.allclose(measured, bounds), f'Invalid {key} {side} bounds')


def read_checkpoint(cfg):
    root = Path(cfg['checkpoint_path'])
    protocol = json.loads((root/'protocol.json').read_bytes())
    # Older protocols include training logs in "files". Only the inference
    # payload is restored. The newer commanded-hand protocol omits that field.
    for name in FILES:
        size = (root/name).stat().st_size
        require(size > 0 and size == protocol.get('files', {}).get(name, size), f'Invalid Psi0 file size: {name}')
    run = json.loads((root/'run_config.json').read_bytes())
    stats = json.loads((root/'dataset_statistics.json').read_bytes())
    validate_metadata(cfg, protocol, run, stats)
    return root, protocol, run


@contextmanager
def seeded_noise(torch, noise):
    """Inject one NumPy-seeded sample. serve_policy serializes get_action calls."""
    original = torch.randn
    calls = []

    def randn(*size, **kwargs):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list)) else tuple(size)
        if shape == tuple(noise.shape):
            calls.append(shape)
            return noise.to(kwargs.get('device') or 'cpu', kwargs.get('dtype') or torch.float32)
        return original(*size, **kwargs)

    torch.randn = randn
    try:
        yield
        require(len(calls) == 1, 'Expected one Psi0 initial action noise sample')
    finally:
        torch.randn = original


class Model:
    history_length = 1
    video_frames = 0
    image_inputs = 'current'

    def __init__(self, cfg):
        root, protocol, run = read_checkpoint(cfg)
        source = ROOT/cfg['config']['psi0_src']
        vlm_dir = ROOT/cfg['config']['vlm_dir']
        require((vlm_dir/'config.json').is_file() and (vlm_dir/'tokenizer.json').is_file(),
                f'Missing Psi0 processor files in {vlm_dir}')
        if source.is_dir():
            sys.path.insert(0, str(source))
        import torch
        import transformers
        import diffusers
        import psi
        from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
        from safetensors.torch import load_file
        from torchvision.transforms import v2
        from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
        from psi.config.model_psi0 import Psi0ModelConfig
        from psi.config.transform_psi0_sonic import SonicActionStateTransform
        from psi.models.psi0 import Psi0Model

        if source.is_dir():
            require(Path(psi.__file__).resolve().is_relative_to(source.resolve()), 'Unexpected Psi0 source')
        self.torch = torch
        device = torch.device(cfg['device'])
        # Ignore all training-machine paths. Bounds and CLIP embeddings are local.
        mc = Psi0ModelConfig(**dict(run['model'], model_name_or_path=str(vlm_dir),
                                    pretrained_action_header_path=None, pooled_text_encoder_path=str(root),
                                    pooled_cache_path=str(root/'clip_pooled_cache.pt'), resnet_store_path=None))
        field = dict(run['data']['transform']['field'], stat_path=str(root/'dataset_statistics.json'))
        self.field = SonicActionStateTransform.model_construct(**field)
        self.prompt = cfg['instruction'].strip().lower()
        cache = torch.load(root/'clip_pooled_cache.pt', map_location='cpu', weights_only=True)
        require(self.prompt in cache, 'Psi0 checkpoint has no pooled CLIP entry for the task instruction')
        self.pooled = cache[self.prompt][None].to(device)
        require(tuple(self.pooled.shape) == (1, mc.pooled_projection_dim), 'Unexpected CLIP embedding shape')

        # The post-trained tokenizer differs from the stock Qwen3-VL tokenizer.
        config = AutoConfig.from_pretrained(vlm_dir, local_files_only=True)
        config._attn_implementation = 'sdpa'
        config.dtype = config.vision_config.dtype = config.text_config.dtype = torch.bfloat16
        vlm = Qwen3VLForConditionalGeneration(config).to(dtype=torch.bfloat16)
        weights = load_file(str(root/'model.safetensors'), device='cpu')
        require({k.partition('.')[0] for k in weights} == {'vlm_model', 'action_header'},
                'Expected Psi0 VLM and action expert weights')
        state = {k.removeprefix('vlm_model.'): weights.pop(k) for k in list(weights) if k.startswith('vlm_model.')}
        state['lm_head.weight'] = state['model.language_model.embed_tokens.weight']
        vlm.load_state_dict(state, strict=True)
        del state
        net = Psi0Model(model_cfg=mc, vlm_model=vlm)
        net.action_header.load_state_dict({k.removeprefix('action_header.'): v for k, v in weights.items()}, strict=True)
        del weights
        net.vlm_processor = AutoProcessor.from_pretrained(vlm_dir, local_files_only=True)
        net.noise_scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=mc.train_diffusion_steps)
        net.action_horizon, net.action_dim, net.device = ROWS, WIDTH, device
        self.net = net.to(device).eval()
        self.tf = v2.Compose([v2.Resize(IMAGE_HW, interpolation=v2.InterpolationMode.NEAREST), v2.CenterCrop(IMAGE_HW)])
        self.sampling_steps = int(mc.eval_diffusion_steps)
        self.execution_steps = int(mc.action_exec_horizon)
        self.info = dict(variant='psi0', image_inputs=self.image_inputs, checkpoint_step=protocol['global_step'],
                         training_data=protocol.get('training_data', protocol.get('dataset')),
                         hand_rows=protocol.get('hands', 'measured DFX6'), prompt=self.prompt, device=str(device),
                         action_rows=ROWS, execution_steps=self.execution_steps, sampling_steps=self.sampling_steps,
                         noise='NumPy default_rng(seed), float32, shape (1,30,76)', psi_source=str(psi.__file__),
                         param_dtypes=dict(Counter(str(p.dtype) for p in self.net.parameters())),
                         versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                                       diffusers=diffusers.__version__))

    def get_action(self, obs):
        from PIL import Image
        torch = self.torch
        views = [np.asarray(obs['images'][view]) for view in CAMERAS]
        require(all(v.dtype == np.uint8 and v.shape == (480, 640, 3) for v in views),
                'Expected raw 480x640x3 uint8 RGB views')
        images = [self.tf(Image.fromarray(np.ascontiguousarray(view))) for view in views]
        state = np.asarray(obs['state'], np.float32)
        require(state.shape == (STATE,) and np.isfinite(state).all(), 'Expected a finite G1 state44')
        normalized = np.asarray(self.field.normalize_state_func(state), np.float32)
        states = torch.from_numpy(normalized[None, None]).to(self.net.device)
        noise = torch.from_numpy(np.random.default_rng(int(obs['seed'])).standard_normal((1, ROWS, WIDTH))
                                 .astype(np.float32))
        with torch.inference_mode(), seeded_noise(torch, noise):
            out = self.net.predict_action(observations=[images], states=states, traj2ds=None,
                                          instructions=[self.prompt], num_inference_steps=self.sampling_steps,
                                          pooled_projections=self.pooled)
        action = np.asarray(self.field.denormalize(out.float().cpu().numpy()[0]), np.float32)
        require(action.shape == (ROWS, WIDTH) and np.isfinite(action).all(), 'Expected 30 finite G1 action76 rows')
        return dict(action=action, execution_steps=self.execution_steps, sampling_steps=self.sampling_steps)
