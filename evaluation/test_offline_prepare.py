"""CPU-only checks. Run from the checkout with python -B -m unittest evaluation.test_offline_prepare."""
from contextlib import ExitStack
import hashlib
import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml

from evaluation import collection_install, offline_prepare as offline
from evaluation.task_suites import task_config


def digest(data):
    return hashlib.sha256(data).hexdigest()


class OfflineTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve() / 'new checkout'
        self.root.mkdir()
        stack.enter_context(patch.object(offline, 'ROOT', self.root))
        stack.enter_context(patch.dict(os.environ, HB_OFFLINE='1'))
        stack.enter_context(patch.dict('sys.modules', {'huggingface_hub': None}))
        for target in ('socket.socket.connect', 'socket.getaddrinfo', 'subprocess.Popen'):
            stack.enter_context(patch(target, side_effect=AssertionError(f'Unexpected {target}')))

    def put(self, name, data=b'local'):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
        return path

    def test_explicit_opt_in(self):
        os.environ.update(HB_OFFLINE='0', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='0')
        self.assertFalse(offline.configure_offline())
        self.assertEqual(os.environ['HF_DATASETS_OFFLINE'], '0')
        with self.assertRaisesRegex(ValueError, 'HB_OFFLINE'):
            offline.prepare('a8')
        os.environ.update(HB_OFFLINE='1', HF_HUB_OFFLINE='0')
        self.assertTrue(offline.configure_offline())
        for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
            self.assertEqual(os.environ[key], '1')

    def test_all_yaml_preparations_are_covered(self):
        folder = collection_install.ROOT / 'evaluation/tasks/g1'
        tasks = {p.stem for p in folder.glob('*.yaml') if yaml.safe_load(p.read_text(encoding='utf-8')).get('prepare')}
        self.assertEqual(tasks, offline.PREPARED_TASKS)

    def test_empty_bundle_fails_locally(self):
        from evaluation.task_suites.a11 import assets
        with patch.object(assets, 'ROOT', self.root), patch.object(task_config, 'REPO', self.root), \
                patch.object(task_config, 'DEFAULT_CONFIGS', {k: self.root / k for k in ('A3', 'A7')}):
            for task in sorted(offline.PREPARED_TASKS):
                with self.subTest(task=task), self.assertRaises(FileNotFoundError):
                    offline.prepare(task, check_only=True)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_a11_archive_keeps_existing_files_and_extracts_missing_ones(self):
        from evaluation.task_suites.a11 import assets, cases

        name = 'assets/objects/eval/parcel_a11_larger_carton/asset.json'
        release = (assets.ROOT / name).read_bytes()
        carton = self.put(name, b'{"local": "edit"}')
        cache = self.root / 'cache/a11'
        cache.mkdir(parents=True)
        for filename in ('inputs.zip', 'rooms.zip', '040_usd.zip'):
            with zipfile.ZipFile(cache / filename, 'w') as archive:
                if filename == 'inputs.zip':
                    archive.writestr(name, release)
        with (
            patch.multiple(assets, ROOT=self.root, CACHE=cache, INPUTS=('inputs.zip', 'rooms.zip'), CHECKPOINT=()),
            patch.object(assets, 'fetch', side_effect=AssertionError('no download expected')),
            patch.object(cases, 'cases', return_value=[]),
            patch('builtins.print'),
        ):
            assets.install(check_only=True)
            self.assertEqual(carton.read_bytes(), b'{"local": "edit"}')  # an existing file is kept
            carton.unlink()
            with self.assertRaises(FileNotFoundError):
                assets.install(check_only=True)
            assets.install()
            self.assertEqual(carton.read_bytes(), release)

    def test_shared_archive_never_calls_hub(self):
        with patch.object(task_config, 'REPO', self.root):
            entry = dict(dataset='test', path='sim/a', revision='pin')
            with self.assertRaises(FileNotFoundError):
                task_config._published(entry)
            archive = self.put('cache/initial_scene.tar.gz')
            self.assertEqual(task_config._published(entry), archive)

    def test_unmaterialized_or_escaping_paths(self):
        self.put('scene.usdc', b'version https://git-lfs.github.com/spec/v1\n')
        for name in ('scene.usdc', '../host', self.root / 'absolute'):
            with self.subTest(path=name), self.assertRaises(ValueError):
                offline._file(name)

    def test_a2_registration_and_missing_link_check(self):
        self.put('cache/collection/models/A2/pin/model/config.json',
                       {'dataset': {'fps': 50}, 'contract': {'name': 'g1_sonic_cmd'}})
        model = dict(revision='pin', prefix='model', files=['config.json'])
        release = dict(model=model, runtime={'files': []}, alias='reference')
        lock = self.put('evaluation/collection_releases.json', {'A2': release})
        self.put('evaluation/a2/assets.lock.json', {'files': []})
        self.put('evaluation/a2/e_scenes.lock.json', {'scenes': {}, 'files': ['asset']})
        data = self.put('cache/collection/datasets/a2_e10/asset')
        registry = self.put('cache/collection_install/policies.json', {'OTHER': {}})
        receipt = self.root / 'cache/collection_install/A2.json'
        source = 'assets/bundles/user/a2_e10/source'
        with patch.object(collection_install, 'LOCK', lock):
            offline.prepare('a2', check_only=True)
            self.assertFalse(receipt.exists())
            self.assertFalse((self.root / source).is_symlink())
            # Windows test hosts can lack symlink privileges. Exercise receipts independently.
            with patch.object(offline, '_source_link') as create_link:
                offline.prepare('a2')
                create_link.assert_called_once_with(source, Path('cache/collection/datasets/a2_e10'), False)
                self.assertEqual(json.loads(receipt.read_text())['release_lock_sha256'],
                                 collection_install.release_digest('A2'))
                self.assertEqual(json.loads(receipt.read_text())['source_links'][source], 'cache/collection/datasets/a2_e10')
                release['startup_motion'] = 'changed'
                lock.write_text(json.dumps({'A2': release}))
                offline.prepare('a2')
                self.assertEqual(json.loads(receipt.read_text())['release_lock_sha256'],
                                 collection_install.release_digest('A2'))
            policies = json.loads(registry.read_text())
            self.assertIn('OTHER', policies)
            self.assertEqual(policies['ACT/reference']['path'], 'cache/collection/models/A2/pin/model')
            data.unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'a2_e10/asset'):
                offline.prepare('a2')

    def test_relative_dataset_link(self):
        source = 'assets/bundles/user/a2_e10/source'
        dataset = 'cache/collection/datasets/a2_e10'
        target = self.put(dataset + '/asset').parent
        if os.name == 'nt':
            # Verify the exact symlink request without requiring Windows developer mode.
            with patch.object(Path, 'symlink_to', side_effect=PermissionError()) as create, \
                    self.assertRaises(PermissionError):
                offline._source_link(source, dataset, False)
            actual = create.call_args.args[0]
        else:
            offline._source_link(source, dataset, False)
            offline._source_link(source, dataset, False)
            actual = os.readlink(self.root / source)
        self.assertFalse(Path(actual).is_absolute())
        self.assertEqual(((self.root / source).parent / actual).resolve(), target)

    def test_capture_files(self):
        for task in ('a4', 'a9', 'b1'):
            cases = importlib.import_module(f'evaluation.task_suites.{task}.cases')
            if task == 'a4':
                for path in (*cases.SCENE_FILES, cases.DISPLAY):
                    self.put(path)
            files = cases.kosmo_files(cases.generalization_cases())
            self.assertEqual(len(files), 5)
            for name in files:
                self.put('assets/external/kosmo/' + name)
            offline.prepare(task)
        (self.root / 'assets/external/kosmo' / files[0]).unlink()
        with self.assertRaises(FileNotFoundError):
            offline.prepare('b1')

    def test_crops_and_all_start_tables(self):
        for task in ('a8', 'a30'):  # the rooms the task's prepare step crops
            prepare = (Path(offline.__file__).parent / f'tasks/g1/{task}.yaml').read_text(encoding='utf-8')
            self.assertTrue(all(scene in prepare for scene in offline.E_ROOMS[task]), task)
        self.enterContext(patch.dict(offline.E_ROOMS, {task: tuple(map(str, range(5))) for task in ('a8', 'a30')}))
        self.put('assets/scenes/project/hws_079_a8/splat_cleanup.usdc')
        for i in range(5):
            self.put(f'cache/kosmo_a8/{i}/scene.usdc')
            self.put(f'cache/a30_kosmo/{i}/scene_a30.usdc')
        offline.prepare('a8')
        table = 'evaluation/task_suites/a30/starts.json'
        self.put(table, dict(episodes=[dict(episode=i) for i in range(150)]))
        offline.prepare('a30')
        self.put(table, dict(episodes=[dict(episode=i) for i in range(149)]))
        with self.assertRaisesRegex(ValueError, 'start table'):
            offline.prepare('a30')
        (self.root / table).unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'starts.json'):
            offline.prepare('a30')

    def test_prebuilt_basket_and_b8(self):
        for sid in ('003', '080', '085', '079', '002'):
            for task in ('a20', 'b5'):
                self.put(f'assets/scenes/project/humanworld_{sid}_{task}_flat/collision.usdc')
        for item in ('wood_brick_001', 'wood_cube_001'):
            self.put(f'assets/objects/project/{item}/{item}.usdc')
        self.put('configs/examples/b8_generalization_plan.json')
        data = self.put('cache/b8_generalization/input')
        case = dict(task_config='input', files_sha256=dict(task_config=digest(b'local')))
        self.put('cache/b8_generalization/manifest.json',
                 dict(task='b8', plan_sha256=digest(b'local'), runtime_prepared=True, cases=[case] * 300))
        for task in ('a20', 'b5', 'b8'):
            offline.prepare(task)
        data.write_bytes(b'other')
        with self.assertRaisesRegex(ValueError, 'cache receipt'):
            offline.prepare('b8')


if __name__ == '__main__':
    unittest.main()
