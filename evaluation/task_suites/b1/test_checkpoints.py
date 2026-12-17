"""CPU-only tests for B1 rollout receipts. No Hub access or simulator required."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.task_suites import runtime_receipt
from evaluation.task_suites.b1 import checkpoints


class B1Receipts(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.lock = json.loads(checkpoints.G1_LOCK.read_text(encoding='utf-8'))
        self.file = self.root / 'lock.json'
        self.enterContext(patch.object(checkpoints, 'G1_LOCK', self.file))
        (self.root / 'model.py').write_bytes(b'')

    def files(self, folder, records):
        folder.mkdir(parents=True, exist_ok=True)
        for name in records:
            payload = name.encode()
            if name == 'model.safetensors.index.json':
                shards = [key for key in records if key.endswith('.safetensors')]
                payload = json.dumps({'weight_map': dict(enumerate(shards))}).encode()
            (folder / name).write_bytes(payload)
            records[name] = dict(size=len(payload), sha256=hashlib.sha256(payload).hexdigest())

    def receipt(self, name, folder):
        self.file.write_text(json.dumps(self.lock), encoding='utf-8')
        config = dict(folder=self.root, checkpoint_path=folder)
        client = SimpleNamespace(resolve_policy=lambda _: config)
        with patch.dict(sys.modules, policy_client=client):
            return runtime_receipt._policies(SimpleNamespace(task='B1', policy=[name]))[name]

    def test_groot_inference_snapshot_needs_no_training_state(self):
        group = self.lock['families']['groot']
        entry = group['tasks']['b1']
        name = group['family'] + '/' + entry['name']
        self.assertIn('trainer_state.json', checkpoints.MODELS[name]['files'])
        self.assertNotIn('trainer_state.json', entry['files'])
        folder = self.root / entry['name']
        self.files(folder, entry['files'])
        policy = self.receipt(name, folder)
        self.assertEqual(policy['checkpoint'], dict(repo=group['repo'], revision=group['revision'],
                                                   prefix=entry['folder'], files=entry['files']))
        self.assertTrue(policy['model_sha256'])
        (folder / 'protocol.json').write_bytes(b'x' * len('protocol.json'))
        with self.assertRaisesRegex(ValueError, 'protocol.json'):
            self.receipt(name, folder)

    def test_psi0_verifies_shared_processor(self):
        group = self.lock['families']['psi0']
        entry = group['tasks']['b1']
        name = group['family'] + '/' + entry['name']
        folder = self.root / entry['name']
        self.files(folder, entry['files'])
        with self.assertRaisesRegex(ValueError, 'Missing or incomplete'):
            self.receipt(name, folder)
        self.files(self.root / group['shared']['folder'], group['shared']['files'])
        self.assertEqual(self.receipt(name, folder)['checkpoint']['shared'], group['shared'])

    def test_legacy_and_participant_receipts(self):
        folder = self.root / 'custom'
        model = dict(repo='test', revision='legacy', files={'model.pt': {}})
        self.files(folder, model['files'])
        with patch.dict(checkpoints.MODELS, {'Other/legacy': model}):
            self.assertEqual(self.receipt('Other/legacy', folder)['checkpoint']['revision'], 'legacy')
        self.assertEqual(self.receipt('Other/new', folder)['checkpoint'], {})
