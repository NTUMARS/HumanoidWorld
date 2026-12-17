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

    def test_a11_release_carton_digests_match_the_published_files(self):
        from evaluation.task_suites.a11 import assets

        files = json.loads((assets.ROOT / 'evaluation/assets/humanoidworld.lock.json').read_bytes())['files']
        self.assertEqual(len(assets.RELEASE_CARTONS), 3)
        for name, expected in assets.RELEASE_CARTONS.items():
            with self.subTest(name=name):
                if name in files:
                    self.assertEqual(files[name]['sha256'], expected)
                else:
                    self.assertEqual(digest((assets.ROOT / name).read_bytes()), expected)

    def test_a11_archive_accepts_the_release_copy_and_rejects_other_changes(self):
        from evaluation.task_suites.a11 import assets, cases

        name = 'assets/objects/eval/parcel_a11_larger_carton/asset.json'
        carton = self.put(name, (assets.ROOT / name).read_bytes())
        original = carton.read_bytes().replace(b'CC-BY-4.0', b'original license')
        self.assertNotEqual(original, carton.read_bytes())
        cache = self.root / 'cache/a11'
        cache.mkdir(parents=True)
        for filename in ('inputs.zip', 'rooms.zip', '040_usd.zip'):
            with zipfile.ZipFile(cache / filename, 'w') as archive:
                if filename == 'inputs.zip':
                    archive.writestr(name, original)
        inputs = {key: digest((cache / key).read_bytes()) for key in ('inputs.zip', 'rooms.zip')}
        with (
            patch.multiple(assets, ROOT=self.root, CACHE=cache, INPUTS=inputs, CHECKPOINT={},
                           ROOM_SHA=digest((cache / '040_usd.zip').read_bytes())),
            patch.object(cases, 'cases', return_value=[]),
            patch('builtins.print'),
        ):
            assets.install(check_only=True)
            self.assertEqual(digest(carton.read_bytes()), assets.RELEASE_CARTONS[name])
            carton.write_bytes(original)
            assets.install(check_only=True)
            changed = original.replace(b'original license', b'unexpected edit')
            carton.write_bytes(changed)
            for check_only in (True, False):
                with self.assertRaisesRegex(ValueError, 'Existing asset differs'):
                    assets.install(check_only=check_only)
                self.assertEqual(carton.read_bytes(), changed)
            (cache / 'inputs.zip').write_bytes(b'invalid archive')
            with self.assertRaisesRegex(ValueError, 'Existing asset differs'):
                assets.install(check_only=True)

    def test_shared_archive_never_calls_hub_and_keeps_hash_checks(self):
        with patch.object(task_config, 'REPO', self.root):
            entry = dict(sha256=digest(b'local'), dataset='test', path='sim/a', revision='pin')
            with self.assertRaises(FileNotFoundError):
                task_config._published(entry)
            archive = self.put('cache/initial_scene.tar.gz')
            self.assertEqual(task_config._published(entry), archive)
            archive.write_bytes(b'other')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                task_config._published(entry)

    def test_unmaterialized_or_escaping_paths(self):
        self.put('scene.usdc', b'version https://git-lfs.github.com/spec/v1\n')
        for name in ('scene.usdc', '../host', self.root / 'absolute'):
            with self.subTest(path=name), self.assertRaises(ValueError):
                offline._file(name)

    def test_a2_registration_and_missing_link_check(self):
        cfg = self.put('cache/collection/models/A2/pin/model/config.json',
                       {'dataset': {'fps': 50}, 'contract': {'name': 'g1_sonic_cmd'}})
        model = dict(revision='pin', prefix='model', files={
            'config.json': dict(size=cfg.stat().st_size, sha256=digest(cfg.read_bytes()))})
        release = dict(model=model, runtime={'files': {}}, alias='reference')
        lock = self.put('evaluation/collection_releases.json', {'A2': release})
        self.put('evaluation/a2/assets.lock.json', {'files': {}})
        self.put('evaluation/a2/e_scenes.lock.json', {'scenes': {}, 'files': {
            'asset': dict(size=5, sha256=digest(b'local'))}})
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
            data.write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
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

    def test_capture_files_and_checksums(self):
        for task in ('a4', 'a9', 'b1'):
            cases = importlib.import_module(f'evaluation.task_suites.{task}.cases')
            if task == 'a4':
                for path in (*cases.SCENE_FILES, cases.DISPLAY):
                    self.put(path)
            files = cases.kosmo_files(cases.generalization_cases())
            self.assertEqual(len(files), 5)
            for name, _, _ in files:
                self.put('assets/external/kosmo_assets/' + name)
            with patch.object(cases, 'kosmo_files', return_value=[(n, digest(b'local'), 5) for n, _, _ in files]):
                if task == 'a4':
                    with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                        offline.prepare(task)
                with patch.object(offline, 'A4_INPUTS', {k: digest(b'local') for k in offline.A4_INPUTS}):
                    offline.prepare(task)

    def test_crops_and_all_start_tables(self):
        lock = dict(files={str(i): dict(local=f'rooms/{i}/scene.usdc') for i in range(5)})
        lock['groups'] = {f'rooms:{task}_e': sorted(lock['files']) for task in ('a8', 'a30')}
        self.put('evaluation/assets/kosmo_assets.lock.json', lock)
        self.put('assets/scenes/project/hws_079_a8/splat_cleanup.usdc')
        for i in range(5):
            self.put(f'cache/kosmo_a8/{i}/scene.usdc')
            self.put(f'cache/a30_kosmo/{i}/scene_a30.usdc')
        offline.prepare('a8')
        base = 'datasets/a30-umbrella-stand'
        self.put(base + '/meta/info.json', {})
        self.put(base + '/meta/sim_episodes.jsonl',
                 '\n'.join(json.dumps(dict(episode_index=i)) for i in range(150)).encode())
        for i in range(150):
            for kind in ('data', 'sim'):
                self.put(f'{base}/{kind}/chunk-000/episode_{i:06d}.parquet')
        offline.prepare('a30')
        (self.root / base / 'sim/chunk-000/episode_000149.parquet').unlink()
        with self.assertRaisesRegex(FileNotFoundError, '000149'):
            offline.prepare('a30')

    def test_prebuilt_basket_and_b8(self):
        self.put('configs/examples/basket_generalization_300_unique_scene_lock.json', dict(input_sha256={}))
        self.put('configs/examples/b5_policy_evaluation/inputs.json', dict(files={'common': {}}))
        self.put('configs/examples/b5_policy_evaluation/generalization_20261129.json', dict(input_sha256={}))
        for sid in ('003', '080', '085', '079', '002'):
            for task in ('a20', 'b5'):
                folder = f'assets/scenes/project/humanworld_{sid}_{task}_flat'
                self.put(folder + '/collision.usdc')
                self.put(folder + '/derivation.json', dict(collision_usdc_sha256=digest(b'local')))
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
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            offline.prepare('b8')

    def test_b5_scene_drift_is_detected_without_git_history(self):
        folder = 'configs/examples/b5_policy_evaluation/'
        path = 'configs/scenes/room.json'
        current = self.put(path, {'robot': {'height': 1}})
        locked = current.read_bytes()
        pin = digest(locked)
        self.put(folder + 'inputs.json', {'files': {'eai': {path: pin}}})
        self.put(folder + 'generalization_20261129.json', {'input_sha256': {}})
        offline._check_locked_manifests('b5')
        current.write_text('{"robot": {"height": 2}}')
        with self.assertRaisesRegex(ValueError, 'missing archived input'):
            offline._check_locked_manifests('b5')
        archive = self.root / 'configs/locked_inputs' / (pin + '.json')
        archive.parent.mkdir()
        archive.write_bytes(locked)
        with self.assertRaisesRegex(ValueError, '/robot/height'):
            offline._check_locked_manifests('b5')
        archive.write_bytes(current.read_bytes())
        with self.assertRaisesRegex(ValueError, 'invalid archived input checksum'):
            offline._check_locked_manifests('b5')


if __name__ == '__main__':
    unittest.main()
