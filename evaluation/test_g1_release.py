"""Release contract tests. No GPU, downloaded weights or Hub access required."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from evaluation import controller_network as transport, run
from evaluation.hb_eval.reporting import Report
from evaluation.hb_eval.summary import format_cells
from evaluation.runners.scaled_assets import ensure_variants


@unittest.skipUnless(sys.platform.startswith('linux'), 'G1 filesystem locking requires Linux')
class ScaledGeometry(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.source = root / 'assets/objects/project/input'
        self.source.mkdir(parents=True)
        target = self.source.parent / 'scaled'
        target.mkdir()
        self.output = target / 'item.usdc'
        self.manifest = target / 'asset.json'
        self.variants = {'scaled': (1.3, 1., 1.3)}
        self.meta = dict(id='object:project:scaled', geometry={}, physics=dict(mass_kg=.5002))
        (root / 'assets/index.json').write_text(json.dumps(
            dict(assets={self.meta['id']: 'objects/project/scaled/asset.json'})))
        for folder in (self.source, target):
            usd = (folder / 'item.usdc').relative_to(root).as_posix()
            spec = dict(self.meta, files=dict(newton_usd=usd, visual_usd=usd))
            (folder / 'asset.json').write_text(json.dumps(spec))
        (self.source / 'item.usdc').write_bytes(b'original')
        self.calls = 0

    def build(self, name, scale, staging):
        import time
        self.calls += 1
        self.assertNotEqual(staging, self.output.parent)
        (staging / 'item.usdc').write_bytes(b'scaled')
        time.sleep(.02)
        return self.meta, self.meta

    def test_parallel_first_use_and_stale_output(self):
        from concurrent.futures import ThreadPoolExecutor

        def prepare():
            with contextlib.redirect_stdout(io.StringIO()):
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futures = [pool.submit(ensure_variants, self.root, self.source, self.variants, self.build)
                               for _ in range(3)]
                    for result in futures:
                        result.result()

        self.output.write_bytes(b'double')
        meta = self.manifest.read_bytes()
        prepare()
        self.assertEqual(self.output.read_bytes(), b'scaled')
        prepare()
        self.assertEqual(self.calls, 1)
        self.output.write_bytes(b'broken')
        prepare()
        self.assertEqual(self.calls, 2)
        self.assertEqual(self.output.read_bytes(), b'scaled')
        self.assertEqual(self.manifest.read_bytes(), meta)

    def test_registered_physics_checked_before_publication(self):
        self.output.write_bytes(b'prior')
        self.meta['physics']['mass_kg'] = .8454
        with self.assertRaisesRegex(ValueError, 'scaled physics'):
            ensure_variants(self.root, self.source, self.variants, self.build)
        self.assertEqual(self.output.read_bytes(), b'prior')
        self.assertEqual(json.loads(self.manifest.read_bytes())['physics']['mass_kg'], .5002)


class ScanQuality(unittest.TestCase):
    def test_textured_wall_and_clear_colours(self):
        import numpy as np
        from evaluation.runners import a1_policy_eval, a8_policy_eval, a30_policy_eval, b1_policy_eval

        # The chest camera can point straight at a light grey wall (A1 B001).
        wall = np.repeat(np.arange(151, 174, dtype=np.uint8)[None, :, None], 3, axis=2)
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        for runner in (a1_policy_eval, a8_policy_eval, a30_policy_eval, b1_policy_eval):
            self.assertEqual(runner.GREY_VOID, .30)
            self.assertAlmostEqual(runner.grey_share(wall), 3 / 23)
            for grey in (90, 162, 168):
                frame.fill(0)
                frame[:3] = np.arange(grey - 1, grey + 2)[:, None, None]
                self.assertEqual(runner.grey_share(frame), .30)
                frame[3, 0] = grey
                self.assertGreater(runner.grey_share(frame), runner.GREY_VOID)
                frame[:] = [grey, grey + 12, grey]
                self.assertEqual(runner.grey_share(frame), 0.)

    def test_late_scan_reuses_pose_and_both_views(self):
        import numpy as np
        from evaluation.runners.rigid_live_cameras import LiveCameraProcess

        frame = dict(index=0, body_q=object())
        complete = dict(ego_view=np.full((4, 4, 3), 80), chest=np.full((4, 4, 3), 120))
        missing = dict(complete, chest=np.full((4, 4, 3), 168))
        report = {}
        with patch.object(LiveCameraProcess, 'render', side_effect=[missing, complete]) as render:
            cameras = LiveCameraProcess.__new__(LiveCameraProcess)
            self.assertIs(cameras.render_checked(frame, report), complete)
            self.assertEqual(render.call_count, 2)
            self.assertTrue(all(call.args[0] is frame for call in render.call_args_list))
            self.assertLessEqual(render.call_args_list[1].kwargs['timeout_s'], render.call_args_list[0].kwargs['timeout_s'])
        self.assertEqual(report['render_retries'][0]['flat_background'], {'ego_view': 0., 'chest': 1.})

    def test_persistent_missing_scan_never_reaches_a_policy(self):
        import numpy as np
        from evaluation.runners.rigid_live_cameras import LiveCameraProcess

        cameras = LiveCameraProcess.__new__(LiveCameraProcess)
        missing = dict(ego_view=np.full((4, 4, 3), 162), chest=np.zeros((4, 4, 3)))
        with patch.object(LiveCameraProcess, 'render', return_value=missing) as render:
            with self.assertRaisesRegex(RuntimeError, 'Missing scene scan at frame 12'):
                cameras.render_checked(dict(index=12), {})
            self.assertEqual(render.call_count, 17)
            with self.assertRaises(TimeoutError):
                cameras.render_checked(dict(index=12), {}, timeout_s=0.)
            self.assertEqual(render.call_count, 17)


# The asset library users download: ntumars/HumanoidWorld, main branch (no revision is pinned).
ASSET_LIBRARY = {'id': 'ntumars/HumanoidWorld', 'type': 'dataset'}

class PublicRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = {k: t for k, t in run.load_tasks().items() if t['robot'] == 'g1'}
        cls.selection = json.loads((run.ROOT / 'evaluation/g1-asset-smoke.json').read_bytes())

    def test_score_table_separates_long_task_and_policy_names(self):
        task = 'a1'
        policy = 'Custom/checkpoint_trained_on_all_g1_tasks'
        cells = {(task, policy, 'plain'): dict(success=1, failure=0, infra=0, running=0, planned=1)}
        lines = format_cells(cells, self.specs).splitlines()
        self.assertEqual(lines[-1].split(), [task, policy, 'plain', '1', '1', '100.00%', '0', '0', '0', '1'])
        self.assertEqual(lines[-1].index(policy), lines[-2].index('policy'))
        self.assertEqual(lines[-1].index('plain'), lines[-2].index('category'))

    def test_base_snapshot_and_complete_protocol(self):
        from evaluation.hb_eval import assets
        manifest = assets.release_lock()
        self.assertEqual(manifest['repository'], ASSET_LIBRARY)
        self.assertTrue(all(set(record) in ({'source'}, {'source', 'member'}) for record in manifest['files'].values()))
        self.assertTrue(all(r['source'].startswith(('assets/', 'data/')) for r in manifest['files'].values()))
        self.assertTrue(all(r['source'].startswith('assets/environments/') and r['source'].endswith('.usdz')
                            for r in manifest['files'].values() if 'member' in r))
        self.assertEqual(set(self.specs), set(self.selection))
        self.assertEqual(len(self.specs), 22)
        self.assertEqual(sum(p == 'ACT/asset_probe' for p in self.selection.values()), 19)
        self.assertEqual(len(manifest["files"]), 4175)
        self.assertEqual(set(manifest['tasks']), set(self.specs) | {'runtime_g1'})
        self.assertEqual(len(manifest['tasks']['runtime_g1']), 33)
        self.assertEqual(set(manifest['files']), set().union(*manifest['tasks'].values()))
        self.assertIn('cache/a12/checkpoint/model.pt', manifest['files'])
        for task, spec in self.specs.items():
            self.assertIn(task, manifest['tasks'])
            self.assertEqual(set(spec['categories']), set(run.CATEGORIES) - ({'E'} if task == 'c6' else set()))
            self.assertFalse(spec.get('blocked'))
            self.assertFalse(spec.get('blocked_cases'))
        self.assertEqual(sum(len(s['categories']) for s in self.specs.values()), 131)
        self.assertEqual(sum(sum(s['categories'].values()) for s in self.specs.values()), 7650)

    def test_a2_uses_only_the_registered_release_scenes(self):
        root = run.ROOT / 'evaluation/a2'
        base = json.loads((root / 'assets.lock.json').read_bytes())
        rooms = json.loads((root / 'e_scenes.lock.json').read_bytes())
        self.assertEqual(set(base['scenes']), {'eai_room_fridge_001', 'kosmo_home_crossroom_001'})
        self.assertEqual(len(rooms['scenes']), 10)
        self.assertTrue(all(name.startswith('a2_kosmo_') for name in rooms['scenes']))

    def test_separate_environment_requirements(self):
        install = (run.ROOT / 'scripts/install_g1_pair.sh').read_text()
        for file, required in (
            ('infra/newton/requirements_g1_controller.txt',
             {'cyclonedds', 'newton', 'warp-lang', 'scipy', 'pyyaml', 'tyro', 'trimesh', 'pyglet'}),
            ('infra/newton/requirements_sim_env.txt', {'newton', 'ovrtx', 'isaaclab-ov'}),
            ('evaluation/policy/envs/baselines.txt', {'torch', 'torchvision', 'diffusers'}),
        ):
            with self.subTest(requirements=file):
                self.assertIn(file, install)
                names = set()
                for line in (run.ROOT / file).read_text().splitlines():
                    if not line or line.startswith(('#', '--extra-index-url ')):
                        continue
                    self.assertRegex(line, r'^[a-zA-Z0-9_.-]+==[a-zA-Z0-9_.+-]+$')
                    name = re.sub('[-_.]+', '-', line.split('==')[0].lower())
                    self.assertNotIn(name, names)
                    names.add(name)
                self.assertFalse(required - names)

    def test_large_scan_lock_is_per_worker_gpu(self):
        from evaluation.runners.basket_generalization import cross_scene_lock_path

        def path(card):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=card):
                return cross_scene_lock_path()

        self.assertEqual(path('2'), path('02'))
        self.assertNotEqual(path('2'), path('3'))
        self.assertNotEqual(path('GPU-abcd'), path('GPU-ef01'))
        self.assertEqual(path('0,1'), path(''))
        self.assertEqual(path('../3'), path(''))

    @unittest.skipUnless(sys.platform.startswith('linux'), 'The installer targets Linux')
    def test_missing_uv_fails_before_asset_installation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / 'scripts'
            scripts.mkdir()
            for name in ('g1.sh', 'install_g1_pair.sh'):
                shutil.copyfile(run.ROOT / 'scripts' / name, scripts / name)
            tools = root / 'bin'
            tools.mkdir()
            for name in ('bash', 'dirname', 'mkdir', 'uname', 'python3', 'git', 'sha256sum', 'patch', 'tar'):
                executable = shutil.which(name)
                if executable:
                    (tools / name).symlink_to(executable)
            result = subprocess.run(['bash', 'scripts/g1.sh', '--bundle', '.'], cwd=root,
                                    env={'PATH': str(tools)}, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('Missing installation tools:', result.stderr)
            self.assertIn('uv', result.stderr)
            self.assertIn('apt-get install', result.stderr)
            self.assertNotIn('g1_bundle.py', result.stderr)
            # The same check runs before a download starts.
            result = subprocess.run(['bash', 'scripts/g1.sh', '--download', 'library'], cwd=root,
                                    env={'PATH': str(tools)}, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('Missing installation tools:', result.stderr)
            self.assertNotIn('Downloading', result.stdout)
            self.assertFalse((root / 'library').exists())

    @unittest.skipUnless(sys.platform.startswith('linux'), 'The installer targets Linux')
    def test_prebuilt_wheelhouse_skips_source_compiler_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in ('scripts/g1.sh', 'scripts/install_g1_pair.sh',
                         'infra/newton/requirements_g1_controller.txt',
                         'infra/newton/requirements_sim_env.txt', 'evaluation/policy/envs/baselines.txt'):
                (root / path).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(run.ROOT / path, root / path)
            # Stop at asset restoration. No network, controller or actual install is needed here.
            (root / 'scripts/g1_bundle.py').write_text('raise SystemExit(19)\n')
            tools = root / 'bin'
            tools.mkdir()
            for name in ('bash', 'dirname', 'mkdir', 'uname', 'python3', 'git', 'ldd', 'sha256sum', 'patch', 'tar'):
                if not shutil.which(name):
                    self.skipTest(f'No {name} on this host')
                (tools / name).symlink_to(shutil.which(name))
            (tools / 'uv').symlink_to(shutil.which('python3'))
            def check(*args):
                return subprocess.run(['bash', 'scripts/g1.sh', '--bundle', '.', *args], cwd=root,
                                      env={'PATH': str(tools)}, capture_output=True, text=True, timeout=15)
            result = check()
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('Missing installation tools: gcc', result.stderr)
            wheels = root / 'wheelhouse'
            wheels.mkdir()
            result = check('--wheelhouse', str(wheels))
            if 'requires glibc' in result.stderr:
                self.skipTest('Host glibc is too old for OVRTX')
            self.assertEqual(result.returncode, 19, result.stderr)
            wheels.rename(root / 'wheels')
            result = check()
            self.assertEqual(result.returncode, 19, result.stderr)

    def test_cleaned_inputs_match_task_locks(self):
        def read(path):
            return json.loads((run.ROOT/path).read_bytes())
        layout = read('evaluation/assets/humanoidworld.layout.json')
        self.assertEqual(layout['repository'], ASSET_LIBRARY)
        for path in ('README.md', 'TESTING.md', 'evaluation/G1_PAIR.md'):
            text = (run.ROOT/path).read_text()
            self.assertIn('ntumars/HumanoidWorld', text)
            self.assertIn('scripts/g1.sh --download', text)
            self.assertNotRegex(text, r'HumanoidWorld[^\n]*[0-9a-f]{40}')
        sources = layout['sources']

        def stored(path):
            return sources.get(path, layout['default_prefix'] + path)
        for name in ('inputs.zip', 'rooms.zip'):
            mirror, = (p for p in set().union(*layout['tasks'].values())
                       if '/a11-cabinet-to-window-table/' in p and p.endswith('/evaluation/'+name))
            self.assertEqual(stored(mirror), stored('cache/a11/'+name))
        spec = read('configs/examples/humanworld_kosmo_e_rooms.json')['rooms']['079']
        for task in ('a20', 'b5'):
            root = f'assets/scenes/project/humanworld_079_{task}_flat/'
            recipe = read(root+'derivation.json')
            self.assertEqual(recipe['source_to_task_scan_row_vector'], spec['source_to_task_scan_row_vector'])
            self.assertEqual(recipe['placement_check']['intersecting_triangles'], 0)

    def test_a8_uses_its_own_dining_room_alignment_once(self):
        # Each cleaned chunk already carries the registration in the scan's
        # native coordinates. Applying it again puts a window in front of G1.
        import numpy as np
        layer = (run.ROOT / 'assets/scenes/project/hws_079_a8/visual.usda').read_text()
        self.assertIn('@splat_cleanup.usdc@', layer)
        self.assertIn('@table_patch.usda@', layer)
        self.assertEqual(layer.count('def Xform "Align"'), 1)
        scan = layer.split('def Xform "Scan"', 1)[1]
        matrix = ast.literal_eval(scan.split('matrix4d xformOp:transform = ', 1)[1].splitlines()[0])
        self.assertEqual(matrix, ((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
        room, align, axes = [np.asarray(ast.literal_eval(values)) for values in
                            re.findall(r'matrix4d xformOp:transform = (.+)', layer)]
        spec = json.loads((run.ROOT / 'configs/examples/humanworld_kosmo_e_rooms.json').read_bytes())
        registration = np.array(spec['rooms']['079']['source_to_task_scan_row_vector'])
        local = axes @ registration @ np.linalg.inv(axes)
        # The retained scan's masked point 668 in chunk_0022 must lie on the table.
        sample = np.array([-1.08099699, 0.58924401, -2.30953002, 1.])
        np.testing.assert_allclose(sample @ local @ axes @ align @ room,
                                   [-1.136632, -2.314276, 0.778507, 1.], atol=1e-5)
        cleanup = run.ROOT / 'assets/scenes/project/hws_079_a8/splat_cleanup.usdc'
        if cleanup.is_file():
            from pxr import Usd, UsdGeom
            stage = Usd.Stage.Open(str(cleanup))
            chunks = stage.GetPrimAtPath('/Scene/Align/Scan').GetAllChildren()
            self.assertEqual(len(chunks), 44)
            hidden = 0
            for chunk in chunks:
                # Some USD builds do not register the Gaussian schema as
                # Xformable. Read the local transform explicitly.
                actual = np.asarray(UsdGeom.Xformable(chunk).GetLocalTransformation())
                np.testing.assert_allclose(actual, local, rtol=0., atol=1e-6)
                hidden += np.count_nonzero(np.asarray(chunk.GetAttribute('opacities').Get()) == 0)
            self.assertEqual(hidden, 22141)

    def test_c6_bottle_variants_write_native_coordinates(self):
        from evaluation.runners import c6_generalization as suite
        for variant in (0, 1):
            bottle = dict(name=suite.BOTTLE, position_m=[1., 2., 3.])
            config = dict(layout=dict(add_instances=[bottle]), randomization=dict(L3=dict(robot={})))
            case = suite.forced_case(f'B/bottle_place/{variant}', 190000)
            result = suite.edit_config(config, case)
            self.assertNotEqual(result['bottle_position_m'], [1., 2., 3.])
            self.assertTrue(all(type(x) is float for x in bottle['position_m']))
            self.assertEqual(bottle['position_m'], result['bottle_position_m'])

    def test_diagnostic_model_cannot_be_used_to_publish_scores(self):
        argv = ['run.py', '--robot', 'g1', '--all', '--policy-map', str(run.ROOT/'evaluation/g1-asset-smoke.json')]
        with patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()) as err, \
                self.assertRaises(SystemExit) as aborted:
            run.main()
        self.assertEqual(aborted.exception.code, 2)
        self.assertIn('ACT/asset_probe', err.getvalue())

    def test_a8_instruction_matches_verdict(self):
        config = yaml.safe_load((run.ROOT/self.specs['a8']['task_config']).read_bytes())
        self.assertEqual(config['success']['power_level'], 2)
        self.assertIn('Med', run.task_text(self.specs['a8'], SimpleNamespace(task_text=None)))

    def test_aggregate_covers_all_cells(self):
        # This is a unit test of aggregation, never a model result.
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            args = SimpleNamespace(n=1, pick=None, category=None, task_text=None, budget_s=None,
                                   out=None, results=Path(td))
            report = Report(list(self.specs.values()), self.selection, args)
            for task, policy, group in report.cells:
                report.cells[task, policy, group]['success' if group == 'plain' else 'failure'] = 1
            self.assertEqual(report.finish(0), 0)
            output = json.loads((Path(td)/'diagnostic_summary.json').read_bytes())
            self.assertTrue(output['diagnostic'])
            self.assertEqual(output['overall']['completed'], 131)
            self.assertAlmostEqual(output['overall']['success_rate'], 22/131)
            self.assertEqual(len(output['tasks']), 22)
            self.assertFalse((Path(td)/'evaluation_summary.json').exists())


@unittest.skipUnless(sys.platform == 'linux', 'The simulation controller needs Linux')
class SharedController(unittest.TestCase):
    def test_other_checkout_cannot_lease_a_domain_before_ports_bind(self):
        from evaluation.task_dr.dr_fast import lease_domain
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, HB_ROLLOUT_WRAPPER='env'):
            os.environ['XDG_CACHE_HOME'] = str(Path(td)/'first')
            domain, lease = lease_domain(169)
            with lease:
                os.environ['XDG_CACHE_HOME'] = str(Path(td)/'second')
                other, peer = lease_domain(domain)
                with peer:
                    self.assertNotEqual(other, domain)
                    transport.validate_endpoint(transport.shared_environment(os.environ, other))
            again, claim = lease_domain(domain)
            with claim:
                self.assertEqual(again, domain)

    def test_busy_host_ports_outside_this_cache(self):
        from evaluation.task_dr.dr_fast import lease_domain
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, XDG_CACHE_HOME=td, HB_ROLLOUT_WRAPPER='env'):
            domain, lease = lease_domain(175)
            lease.close()
            for port in (5556 + 2 * domain, 5557 + 2 * domain):
                with socket.socket() as busy:
                    busy.bind(('127.0.0.1', port))
                    chosen, lock = lease_domain(domain)
                    with lock:
                        self.assertNotEqual(chosen, domain)
                        transport.validate_endpoint(transport.shared_environment(os.environ, chosen))

    def test_shared_loopback_lease(self):
        from evaluation.task_dr.dr_fast import lease_domain
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, XDG_CACHE_HOME=td, HB_ROLLOUT_WRAPPER='env'):
            domain, lease = lease_domain(176)
            env = transport.shared_environment(os.environ, domain)
            with lease:
                transport.validate_endpoint(env)
                second, lock = lease_domain(domain)
                with lock:
                    self.assertNotEqual(second, domain)
                with self.assertRaises(RuntimeError):
                    transport.validate_endpoint(dict(env, SONIC_DDS_DOMAIN='0'))
                with socket.socket() as busy:
                    busy.bind(('127.0.0.1', int(env['SONIC_ZMQ_PORT'])))
                    with self.assertRaises(OSError):
                        transport.validate_endpoint(env)
            with self.assertRaises(RuntimeError):
                transport.validate_endpoint(env)
