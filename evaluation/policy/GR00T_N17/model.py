"""G1 two-camera adapter for full Humanoid Benchmark GR00T N1.7 checkpoints.

Derived from the project's main branch at d258fd71. Only load the registered
full-model format. The simulation policy process stays offline and reads no
Python source bundled in a checkpoint.
"""
import json
import os
from pathlib import Path
import re
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[3]
CHUNK = 16
COSMOS = 'nvidia/Cosmos-Reason2-2B'


def speedups():
    """evaluation/inference_speedups.py, loaded by path (this file runs in the policy's own interpreter)."""
    import importlib.util
    path = Path(__file__).resolve().parents[2]/'inference_speedups.py'
    spec = importlib.util.spec_from_file_location('hb_inference_speedups', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

CAMERAS = ('ego_view', 'chest')
HB_TAG = 'new_embodiment'
HB_STATE = (('left_leg', 6), ('right_leg', 6), ('waist', 3), ('left_arm', 7), ('right_arm', 7), ('left_hand', 6),
            ('right_hand', 6), ('projected_gravity', 3))  # the interface's state44, in its order
HB_ACTION = (('motion_token', 64), ('left_hand_joints', 6), ('right_hand_joints', 6))  # sonic_dfx6's 76 columns
HB_FILES = ('config.json', 'model.safetensors.index.json', 'model-00001-of-00002.safetensors',
            'model-00002-of-00002.safetensors', 'processor_config.json', 'statistics.json', 'embodiment_id.json')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def formalize(text):
    """Lowercase the instruction and strip punctuation, as in the training processor."""
    return re.sub(r'[^\w\s]', '', text.lower())


def repo_path(path):
    return (REPO / path).resolve()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validate_metadata(cfg, protocol, model_config, kwargs, embodiment_ids):
    """Reject other robots, task swaps and incompatible action heads before loading Torch."""
    require(cfg.get('action_space') == 'sonic_dfx6', 'GR00T needs the G1 76-column action layout')
    require(protocol.get('robot', 'Unitree G1') == 'Unitree G1', 'Expected a Unitree G1 protocol')
    for key in ('task_dir', 'global_step'):
        if key in cfg:
            require(protocol.get(key) == cfg[key], f'Checkpoint {key} differs from the selected deployment')
    text = formalize(cfg.get('task', ''))
    require(text and text == formalize(cfg.get('instruction', '')),
            'Task instruction differs from the selected GR00T deployment')
    # Early releases declared the contract in protocol.json. Later releases
    # moved it to processor_config.json and statistics.json.
    for key, expected in (
        ('embodiment_tag', HB_TAG), ('state_groups', dict(HB_STATE)),
        ('action_groups', dict(HB_ACTION)), ('action_chunk', CHUNK),
        ('cameras', [f'observation.images.{camera}' for camera in CAMERAS]),
    ):
        if key in protocol:
            require(protocol[key] == expected, f'Unexpected GR00T protocol field {key}')
    require(model_config.get('model_type') == 'Gr00tN1d7'
            and model_config.get('model_name') == kwargs.get('model_name') == COSMOS
            and model_config.get('action_horizon') == kwargs.get('max_action_horizon') == 40
            and model_config.get('state_history_length', 1) == 1
            and not model_config.get('strict_action_padding_mask')
            and not model_config.get('strict_vl_padding_mask')
            and not kwargs.get('strict_action_padding_mask'), 'Unexpected GR00T configuration')
    require(kwargs.get('use_albumentations') and kwargs.get('letter_box_transform') is False
            and kwargs.get('formalize_language') and kwargs.get('use_percentiles')
            and kwargs.get('clip_outliers') and not kwargs.get('use_mean_std')
            and not kwargs.get('apply_sincos_state_encoding') and not kwargs.get('exclude_state'),
            'Unexpected processor configuration')
    modalities = kwargs.get('modality_configs', {}).get(HB_TAG, {})
    require(HB_TAG in embodiment_ids, 'Missing G1 embodiment ID')
    for kind, keys, rows in (
        ('video', CAMERAS, [0]), ('state', dict(HB_STATE), [0]),
        ('action', dict(HB_ACTION), list(range(CHUNK))),
        ('language', ['annotation.human.task_description'], [0]),
    ):
        group = modalities.get(kind, {})
        require(group.get('modality_keys') == list(keys) and group.get('delta_indices') == rows,
                f'Unexpected G1 {kind} order or horizon')
    action_configs = modalities['action'].get('action_configs') or []
    require(len(action_configs) == len(HB_ACTION) and all(c['rep'] == 'ABSOLUTE' for c in action_configs),
            'Expected absolute G1 actions')
    return text


def validate_dimensions(norm):
    for kind, groups in (('state', HB_STATE), ('action', HB_ACTION)):
        require(all(norm.get(kind, {}).get(key, {}).get('dim') == size for key, size in groups),
                f'GR00T {kind} statistics do not match state44/action76')


def validate_observation(obs):
    state = np.asarray(obs['state'], dtype=np.float32)
    require(state.shape == (44,) and np.isfinite(state).all(), 'Expected a finite 44-column G1 state')
    for view in CAMERAS:
        frame = np.asarray(obs['images'][view])
        require(frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[-1] == 3
                and min(frame.shape[:2]) > 0, f'Expected RGB uint8 for {view}')
    return state


def action_chunk(decoded):
    arrays = []
    for key, width in HB_ACTION:
        values = np.asarray(decoded[key], dtype=np.float32)
        require(values.shape == (1, CHUNK, width) and np.isfinite(values).all(),
                f'Invalid GR00T prediction for {key}, expected one finite {CHUNK}x{width} chunk')
        arrays.append(values[0])
    return np.concatenate(arrays, axis=1)


class Model:
    """Serve the current observation only, with the training-time evaluation crop and state layout."""
    history_length = 1
    video_frames = 0

    def __init__(self, cfg):
        root = repo_path(cfg['checkpoint_path'])
        protocol = read_json(root / 'protocol.json')
        for name in HB_FILES:
            size = (root / name).stat().st_size
            if 'files' in protocol:
                require(size == protocol['files'].get(name), f'Checkpoint size differs for {name}')
            if name.endswith('.safetensors'):
                require(size > 1024, f'Missing or unresolved weight shard {name}')
        shards = read_json(root / 'model.safetensors.index.json')['weight_map']
        require(set(shards.values()) == {name for name in HB_FILES if name.endswith('.safetensors')},
                'Unexpected GR00T shard index')
        kwargs = read_json(root / 'processor_config.json')['processor_kwargs']
        ids = read_json(root / 'embodiment_id.json')
        self.text = validate_metadata(cfg, protocol, read_json(root / 'config.json'), kwargs, ids)
        # Do this before importing huggingface_hub, transformers or gr00t.
        hub = repo_path(cfg['config']['hf_hub_cache'])
        revision = cfg['config']['cosmos_revision']
        snapshot = hub / ('models--' + COSMOS.replace('/', '--')) / 'snapshots' / revision
        if not (snapshot / 'config.json').is_file():
            raise FileNotFoundError(f'Missing pinned offline {COSMOS} snapshot at {snapshot}')
        os.environ.update(HF_HUB_CACHE=str(hub), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          NO_ALBUMENTATIONS_UPDATE='1')
        runtime = repo_path(cfg['runtime'])
        use_checkout = (runtime / 'gr00t').is_dir()
        if use_checkout:
            sys.path.insert(0, str(runtime))
        import albumentations
        import cv2
        import huggingface_hub
        import torch
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.model.gr00t_n1d7 import gr00t_n1d7, processing_gr00t_n1d7
        from gr00t.model.gr00t_n1d7.image_augmentations import FractionalCenterCrop

        runtime_root = runtime if use_checkout else Path(sys.prefix).resolve()
        require(Path(gr00t_n1d7.__file__).resolve().is_relative_to(runtime_root),
                'GR00T must come from the configured runtime checkout or its policy environment')
        require(Path(torch.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), 'Foreign torch')
        require(Path(huggingface_hub.constants.HF_HUB_CACHE).resolve() == hub.resolve(),
                'huggingface_hub was imported before the HF cache was set')
        loading = dict(local_files_only=True, revision=revision)
        model, report = gr00t_n1d7.Gr00tN1d7.from_pretrained(root, local_files_only=True, output_loading_info=True,
                                                            transformers_loading_kwargs=loading)
        require(not any(report.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')),
                f'Checkpoint does not load strictly: { {k: v for k, v in report.items() if v} }')
        config = model.config
        require(config.action_horizon == 40 and getattr(config, 'state_history_length', 1) == 1
                and not getattr(config, 'strict_action_padding_mask', False)
                and not getattr(config, 'strict_vl_padding_mask', False), 'Unexpected model configuration')
        rope = self._check_rope(model.backbone.model, torch)
        model.eval()
        self.device = cfg['device']
        model.to(device=self.device, dtype=torch.bfloat16)
        # the shared measured speed-up (evaluation/inference_speedups.py): bfloat16 Conv3d -> slow_conv_dilated3d here
        patch_embed = (speedups().fp32_patch_embed(model.backbone.model.visual.patch_embed, torch)
                       if cfg['config'].get('fp32_patch_embed', True) else 'off (deploy.yml config fp32_patch_embed)')

        kwargs.pop('strict_action_padding_mask', None)
        processor = processing_gr00t_n1d7.Gr00tN1d7Processor(
            **kwargs, statistics=read_json(root / 'statistics.json'),
            embodiment_id_mapping=ids, transformers_loading_kwargs=loading)
        processor.eval()
        validate_dimensions(processor.state_action_processor.norm_params[HB_TAG])
        edge, fraction = kwargs['shortest_image_edge'], kwargs['crop_fraction']
        require(edge is not None and fraction is not None, 'Expected shortest_image_edge and crop_fraction')
        self.transform = albumentations.Compose([  # the training version's eval transform, letter_box_transform False
            albumentations.SmallestMaxSize(max_size=edge, interpolation=cv2.INTER_AREA),
            FractionalCenterCrop(crop_fraction=fraction),
            albumentations.SmallestMaxSize(max_size=edge, interpolation=cv2.INTER_AREA)])
        self.torch, self.model, self.processor, self.tag = torch, model, processor, EmbodimentTag(HB_TAG)
        self.embodiment_id = processor.embodiment_id_mapping[HB_TAG]
        bounds = np.cumsum([0] + [size for _, size in HB_STATE])
        self.slices = [(name, int(a), int(b)) for (name, _), a, b in zip(HB_STATE, bounds[:-1], bounds[1:])]

        self.info = dict(variant='hb', runtime=str(runtime_root), checkpoint_step=protocol.get('global_step'),
                         epoch=protocol.get('epoch_completed'), image_inputs='current',
                         training_data=protocol.get('training_data', protocol.get('dataset')),
                         task_text=self.text, embodiment_id=self.embodiment_id, rope_rebuilt=rope,
                         patch_embed=patch_embed, state_dim=44, action_dim=76,
                         preprocessing=dict(shortest_image_edge=edge, crop_fraction=fraction, letter_box=False),
                         action_rows=CHUNK, sampling_steps=model.action_head.num_inference_timesteps,
                         hand_rows=protocol.get('hands', 'measured DFX6'))

    @staticmethod
    def _check_rope(vlm, torch):
        """The training version rebuilds Qwen3-VL's non-persistent RoPE inv_freq once the backbone is loaded
        (Qwen3Backbone._reset_rotary_inv_freq); this runtime does not: compare with the analytic values, rebuild."""
        text, visual = vlm.language_model.rotary_emb, vlm.visual.rotary_pos_emb
        vision = vlm.config.vision_config
        with torch.device('cpu'):
            fresh = [(text, type(text)(config=vlm.language_model.config, device='cpu').inv_freq),
                     (visual, type(visual)(vision.hidden_size // vision.num_heads // 2).inv_freq)]
        rebuilt = []
        for module, value in fresh:
            value = value.detach().float()
            current = module.inv_freq
            if current.device.type == 'meta' or not torch.equal(current.detach().float().cpu(), value):
                device = 'cpu' if current.device.type == 'meta' else current.device
                module.register_buffer('inv_freq', value.to(device), persistent=False)
                rebuilt.append(type(module).__name__)
            if hasattr(module, 'original_inv_freq'):
                module.original_inv_freq = module.inv_freq.clone()
        return rebuilt

    def inputs(self, obs):
        """The model's batch of one observation, as the training version's processor and collator build it."""
        torch = self.torch
        state = validate_observation(obs)
        views = [self.transform(image=np.ascontiguousarray(obs['images'][view]))['image'] for view in CAMERAS]
        require(all(view.dtype == np.uint8 and view.ndim == 3 for view in views), 'Unexpected transformed image')
        frames = list(torch.stack([torch.from_numpy(view).permute(2, 0, 1) for view in views]))  # (t, view) order
        conversation = [{'role': 'user', 'content': [*({'type': 'image', 'image': frame} for frame in frames),
                                                      {'type': 'text', 'text': self.text}]}]
        text = self.processor.processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
        normalized = self.processor.state_action_processor.apply_state(
            {name: state[a:b][None] for name, a, b in self.slices}, HB_TAG)
        state = np.concatenate([normalized[name] for name, _, _ in self.slices], axis=-1)
        state = np.pad(state, ((0, 0), (0, self.processor.max_state_dim - state.shape[-1]))).astype(np.float32)
        batch = self.processor.collator([dict(vlm_content=dict(text=text, images=frames), state=state,
                                              embodiment_id=self.embodiment_id)])['inputs']
        return {k: v.to(device=self.device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                for k, v in batch.items()}

    def get_action(self, obs):
        torch = self.torch
        batch = self.inputs(obs)
        torch.manual_seed(int(obs['seed']))
        with torch.inference_mode():
            prediction = self.model.get_action(batch)
        decoded = self.processor.decode_action(prediction['action_pred'].float().cpu().numpy(), self.tag)
        return dict(action=action_chunk(decoded), execution_steps=CHUNK, sampling_steps=self.info['sampling_steps'])
