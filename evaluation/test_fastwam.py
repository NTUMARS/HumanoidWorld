"""CPU-only tests for FastWAM. No model weights, upstream code or GPU are loaded."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import yaml

from evaluation.policy.FastWAM import model

PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


class FastWAMChecks(unittest.TestCase):
    def setUp(self):
        self.deploy = yaml.safe_load(Path(model.__file__).with_name('deploy.yml').read_bytes())

    def test_deploy_matches_current_g1_instructions(self):
        cfg = self.deploy
        self.assertEqual((cfg['env'], cfg['action_space']), ('fastwam', 'sonic_dfx6'))
        self.assertNotIn('default_checkpoint', cfg)
        tasks = [entry['task_id'] for entry in cfg['checkpoints'].values()]
        self.assertEqual(len(tasks), len(set(tasks)))
        for name, entry in cfg['checkpoints'].items():
            self.assertEqual(entry['path'], f'checkpoints/FastWAM/{name}')
            spec = yaml.safe_load((model.ROOT/'evaluation/tasks/g1'/f"{entry['task_id']}.yaml").read_bytes())
            text = spec.get('task_text') or yaml.safe_load((model.ROOT/spec['task_config']).read_bytes())['instruction']
            self.assertEqual(entry['instruction'], text.strip())

    def test_lock_holds_the_encoded_instruction_and_the_vae(self):
        lock = json.loads((model.ROOT/'evaluation/assets/g1-models.lock.json').read_bytes())['families']['fastwam']
        for task, record in lock['tasks'].items():
            entry = self.deploy['checkpoints'][record['name']]
            self.assertEqual(entry['task_id'], task)
            self.assertEqual(record['folder'], f"{entry['task_dir']}/step-{entry['global_step']:06d}")
            digest = hashlib.sha256(PROMPT.format(task=entry['instruction']).encode()).hexdigest()
            self.assertEqual(set(record['files']), {'model.pt', 'training_config.yaml', 'dataset_stats.json',
                             'protocol.json', f'text_embeddings/{digest}.t5_len128.wan22ti2v5b.pt'})
        self.assertEqual(self.deploy['config']['vae_dir'], f"checkpoints/FastWAM/{lock['shared']['local']}")
        self.assertIn(model.VAE, lock['shared']['files'])

    def test_metadata_validation(self):
        cfg = dict(task='Pick up the mug.', instruction='Pick up the mug.', task_id='test', task_dir='example',
                   global_step=6000)
        protocol = dict(task_dir='example', global_step=6000, state_dim=44, action_dim=76, cameras=['ego_view', 'chest'])
        data = dict(shape_meta=dict(images=[dict(key='ego_view'), dict(key='chest')], state=[dict(shape=44)],
                                    action=[dict(shape=76)]), concat_multi_camera='horizontal', num_frames=17,
                    video_size=[224, 448], processor=dict(norm_default_mode='min/max', use_stepwise_action_norm=False))
        model.validate_metadata(cfg, protocol, data)
        model.validate_metadata(dict(task='x', instruction='x', task_id='own'), {}, data)  # your own checkpoint
        for change in (dict(global_step=4000), dict(state_dim=78), dict(cameras=['chest', 'ego_view'])):
            with self.assertRaises(ValueError):
                model.validate_metadata(cfg, dict(protocol, **change), data)
        with self.assertRaises(ValueError):
            model.validate_metadata(dict(cfg, task='Put down the mug.'), protocol, data)
        for key, value in (('num_frames', 33), ('concat_multi_camera', 'vertical'), ('video_size', [448, 224])):
            with self.assertRaises(ValueError):
                model.validate_metadata(cfg, protocol, dict(copy.deepcopy(data), **{key: value}))

    def test_narrow_dims(self):
        low, high = np.zeros(4), np.array([1., .009, .01, 0.])
        self.assertEqual(model.narrow_dims(low, high, .01).tolist(), [1, 3])

    def test_first_file(self):
        with TemporaryDirectory() as temp:
            a, b = Path(temp)/'a', Path(temp)/'b'
            with self.assertRaises(ValueError):
                model.first_file(a, b)
            b.touch()
            self.assertEqual(model.first_file(a, b), b)
            a.touch()
            self.assertEqual(model.first_file(a, b), a)


if __name__ == '__main__':
    unittest.main()
