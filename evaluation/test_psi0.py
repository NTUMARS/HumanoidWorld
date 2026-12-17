"""CPU-only tests for PSI0. No model weights, upstream code or GPU are loaded."""
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from evaluation.policy.PSI0 import model


class Tensor:
    def __init__(self, data):
        self.data = data
        self.shape = data.shape

    def to(self, *args):
        return self

    cpu = float = to

    def numpy(self):
        return self.data


class Psi0Checks(unittest.TestCase):
    def test_deploy_matches_current_g1_instructions(self):
        cfg = yaml.safe_load(Path(model.__file__).with_name('deploy.yml').read_bytes())
        self.assertEqual((cfg['env'], cfg['action_space']), ('psi0', 'sonic_dfx6'))
        self.assertNotIn('default_checkpoint', cfg)
        tasks = set()
        for name, entry in cfg['checkpoints'].items():
            self.assertEqual(entry['path'], f'checkpoints/PSI0/{name}')
            task = entry['task_id']
            self.assertNotIn(task, tasks)
            tasks.add(task)
            spec = yaml.safe_load((model.ROOT/'evaluation/tasks/g1'/f'{task}.yaml').read_bytes())
            text = spec.get('task_text') or yaml.safe_load((model.ROOT/spec['task_config']).read_bytes())['instruction']
            self.assertEqual(entry['instruction'], text.strip())
        self.assertEqual(len(tasks), 16)
        self.assertFalse(tasks & {'a1', 'a11', 'a26'})

    def test_protocol_and_run_validation(self):
        cfg = dict(task='Pick up the mug.', instruction='Pick up the mug.', task_id='test',
                   task_dir='example', global_step=4000)
        protocol = dict(model.PROTOCOL, task_dir='example', global_step=4000)
        repack = dict(image_keys=model.PROTOCOL['cameras'], state_keys=['observation.hb44'],
                      action_keys=['action.hb76'], num_past_frames=0, action_chunk_size=30)
        network = dict(action_chunk_size=30, action_dim=76, odim=44, observation_horizon=1, action_exec_horizon=30,
                       noise_scheduler='flow', train_diffusion_steps=1000, eval_diffusion_steps=10,
                       pooled_text_encoder='clip', pooled_cache_path='clip_pooled_cache.pt',
                       model_name_or_path='training/models/'+model.VLM, rtc=False, use_dit=False)
        field = dict(action_norm_type='bounds', normalize_state=True, use_norm_mask=False)
        stats = {}
        for name, key, n in [('action', 'action.hb76', 76), ('state', 'observation.hb44', 44)]:
            stats[key] = dict(min=[0]*n, max=[1]*n)
            field.update({f'{name}_{side}': values for side, values in stats[key].items()})
        images = dict(resize=dict(size=[270, 480]), center_crop=dict(size=[270, 480]),
                      img_aug=False, view_aug=False, adaptive_resize=False)
        run = dict(model=network, data=dict(transform=dict(field=field, model=images, repack=repack)))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            cfg['checkpoint_path'] = temp
            for name in ('model.safetensors', 'clip_pooled_cache.pt'):
                (root/name).write_bytes(b'test')
            (root/'run_config.json').write_text(json.dumps(run))
            (root/'dataset_statistics.json').write_text(json.dumps(stats))
            for extra in ({}, {'files': {'train.log': 300, 'model.safetensors': 4}}):
                (root/'protocol.json').write_text(json.dumps(dict(protocol, **extra)))
                self.assertEqual(model.read_checkpoint(cfg)[0], root)
            (root/'model.safetensors').write_bytes(b'x')
            with self.assertRaisesRegex(ValueError, 'size'):
                model.read_checkpoint(cfg)
        for obj, change in ((cfg, dict(task='Another task')), (protocol, dict(task_dir='wrong')),
                            (protocol, dict(action_dim=78)), (repack, dict(image_keys=repack['image_keys'][::-1])),
                            (field, dict(action_max=[2]*76)), (network, dict(pooled_cache_path='../other.pt'))):
            with patch.dict(obj, change), self.assertRaises(ValueError):
                model.validate_metadata(cfg, protocol, run, stats)

    def test_action_contract_with_stub_network(self):
        adapter = object.__new__(model.Model)
        original = object()
        adapter.torch = SimpleNamespace(from_numpy=Tensor, randn=original, float32=np.float32,
                                        inference_mode=nullcontext)
        adapter.tf = lambda image: image.getpixel((0, 0))[0]
        adapter.field = SimpleNamespace(normalize_state_func=lambda state: state + 2,
                                        denormalize=lambda output: output + 1)
        adapter.prompt, adapter.pooled = 'test task', object()
        adapter.execution_steps, adapter.sampling_steps = 30, 10

        def predict_action(**kw):
            self.assertEqual(kw['observations'], [[7, 9]])
            self.assertEqual(kw['instructions'], [adapter.prompt])
            self.assertIs(kw['pooled_projections'], adapter.pooled)
            self.assertEqual(kw['num_inference_steps'], 10)
            np.testing.assert_array_equal(kw['states'].numpy(), np.full((1, 1, 44), 2))
            return adapter.torch.randn(1, 30, 76)

        adapter.net = SimpleNamespace(device='cpu', predict_action=predict_action)
        obs = dict(seed=60, state=np.zeros(44), images={view: np.full((480, 640, 3), fill, dtype=np.uint8)
                                                       for view, fill in [('chest', 9), ('ego_view', 7)]})
        result = adapter.get_action(obs)
        expected = np.random.default_rng(60).standard_normal((1, 30, 76)).astype(np.float32)[0] + 1
        np.testing.assert_array_equal(result['action'], expected)
        self.assertEqual(result['execution_steps'], 30)
        self.assertIs(adapter.torch.randn, original)
        with self.assertRaisesRegex(ValueError, 'noise'):
            with model.seeded_noise(adapter.torch, Tensor(expected)):
                pass
        self.assertIs(adapter.torch.randn, original)
        with self.assertRaisesRegex(ValueError, 'state44'):
            adapter.get_action(dict(obs, state=np.full(44, np.nan)))
