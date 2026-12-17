"""Success-rate and fixed C6 selection checks. No policies, simulators or downloads."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import run
from evaluation.hb_eval.summary import collect, verdict, _a10_rule
from evaluation.hb_eval.reporting import Report, selected_outputs


class Rates(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tasks = run.load_tasks()
        # The fake rollouts below do not start the Linux controller.
        if sys.platform != 'linux':
            self.enterContext(patch.object(run, 'check_network', return_value=True))

    def write(self, folder, **data):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'policy_result.json').write_text(json.dumps(data))

    def test_public_registry(self):
        tasks = [s for s in self.tasks.values() if s['robot'] == 'g1']
        self.assertEqual(len(tasks), 22)
        self.assertEqual(sum(sum(t['categories'].values()) for t in tasks), 7650)
        self.assertNotIn('a26', self.tasks)
        for task in tasks:
            expected = dict(plain=50, A=100, B=50, C=50, D=50)
            if task['id'] != 'c6':
                expected['E'] = 50
            self.assertEqual(task['categories'], expected, task['id'])

    def test_diagnostics_cannot_be_reported_as_full_runs(self):
        example = Path(__file__).with_name('g1-smoke-policies.json')
        sample = json.loads(example.read_text())
        self.assertEqual(set(sample), {k for k, s in self.tasks.items() if s['robot'] == 'g1'})
        self.assertEqual(sum(v == 'ACT/interface_check' for v in sample.values()), 8)
        with patch.object(sys, 'argv', ['run', '--all', '--robot', 'g1', '--policy-map', str(example)]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            run.main()
        self.assertEqual(error.exception.code, 2)

    def test_no_false_failures(self):
        for key in ('invalid', 'infrastructure_error', 'grey_frames', 'error', 'finalization_error'):
            self.assertEqual(verdict({key: True, 'success': False}), 'infra')
        self.assertEqual(verdict({'success': True, 'evaluation_started': False}), 'infra')
        self.assertEqual(verdict({'success': False, 'stop_reason': 'error: renderer'}), 'infra')
        self.assertEqual(verdict({'success': False, 'stop_reason': 'robot fell'}), 'failure')
        self.assertEqual(verdict({'success': False, 'status': 'initializing'}), 'running')
        self.assertEqual(verdict({'task_success': True, 'success': False}), 'failure')

    def test_retries_filtered_and_nested_pick(self):
        folder = self.root/'eval/a2/M__x/plain'
        self.write(folder/'M/x/c1', success=True)
        self.write(folder/'case001/M/x/c1', success=True)
        self.write(folder/'case002/M/x/c2', success=False)
        self.write(folder/'invalid_attempts/bad', success=False)
        self.write(folder/'c3.failed_dir', success=False)
        (folder/'M/x/c3.failed').touch()
        self.write(self.root/'eval/b6/M__x/A/A001', success=False)
        self.write(self.root/'eval/a26/M__x/A/A001', success=True)
        self.write(self.root/'work/c6/plain/Old_policy/s01', success=True)
        self.write(self.root/'work/b17/plain/My_Policy_x/s01', policy='My_Policy/x', success=True)
        result = collect(self.root, self.tasks)
        self.assertEqual(len(result), 3)
        self.assertEqual(result['a2', 'M/x', 'plain'], dict(success=1, failure=1, infra=1))
        self.assertEqual(result['b17', 'My_Policy/x', 'plain']['success'], 1)

    def test_a10_published_rule(self):
        result = dict(status='completed', success=False, physical_checks={},
                      quality=dict(alignment_error_m=.08, lateral_displacement_m=.12))
        self.assertEqual(verdict(result, _a10_rule()), 'infra')
        result['physical_checks'] = dict(reference_clear=True, stopped=True, active_hands_pushed=True,
                                          hands_only=True, props_unmoved=True, standing=True)
        self.assertEqual(verdict(result, _a10_rule()), 'success')
        result['physical_checks']['standing'] = False
        self.assertEqual(verdict(result, _a10_rule()), 'failure')

    def test_command_and_report(self):
        def execute(cmd, **kwargs):
            if '--out' not in cmd:  # the task's prepare step
                return SimpleNamespace(returncode=0)
            path = Path(cmd[cmd.index('--out')+1])
            path.mkdir(parents=True, exist_ok=True)
            (path/'runs.txt').write_text('M/test 180000 M/test/normal_001\nM/test 180001 M/test/normal_002\n')
            self.write(path/'M/test/normal_001', success=True)
            self.write(path/'M/test/normal_002', success=False)
            self.write(path/'M/test/stale', success=True)
            return SimpleNamespace(returncode=0)
        argv = ['run', '--task', 'c6', '--policy', 'M/test', '--n', '2', '--category', 'plain',
                '--results', str(self.root), '--skip-assets']
        with patch.object(sys, 'argv', argv), patch('policy_client.resolve_policy', return_value={
            'action_space': 'sonic_dfx6'}), patch('policy_client.missing_files', return_value=[]), \
                patch.object(run.subprocess, 'run', execute), contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertEqual(run.main(), 0)
        result = json.loads((self.root/'diagnostic_summary.json').read_text())
        self.assertIn('1/2  50.00%', log.getvalue())
        self.assertEqual(result['overall']['success_rate'], .5)
        self.assertEqual(result['overall']['completed'], 2)

    def test_failure_report(self):
        spec = self.tasks['a8']
        args = SimpleNamespace(out=self.root, results=None, n=3, category=['A'], pick=None, budget_s=None, task_text=None)
        report = Report([spec], {'a8': 'M/p'}, args)
        cmd = ['--out', str(self.root), '--runs-json', json.dumps([f'M/p {i} row{i}' for i in range(3)])]
        self.write(self.root/'row0', invalid=True, success=False)
        (self.root/'row1.failed').touch()
        report.count(spec, 'A', 'M/p', cmd, {}, 1)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(report.finish(1), 1)
        obj = json.loads((self.root/'diagnostic_summary.json').read_text())
        self.assertIsNone(obj['overall']['success_rate'])
        self.assertEqual(obj['overall']['missing'], 1)
        self.assertEqual(obj['overall']['infra'], 2)
        self.assertFalse(obj['complete'])

    def test_a2_infrastructure_pause_preserves_report(self):
        policy = 'ACT/a2_reference50'
        def execute(cmd, **kwargs):
            if '--out' in cmd:
                out = Path(cmd[cmd.index('--out')+1])
                out.mkdir(parents=True, exist_ok=True)
                rows = [f'{policy} {i} {policy}/plain_{i:03d}' for i in range(50)]
                (out/'runs.txt').write_text('\n'.join(rows)+'\n')
                for row in rows[:20]:
                    self.write(out/row.split()[2], evaluation_started=True, success=False)
                (out/'SUMMARY.json').write_text(json.dumps({policy: {'status': 'infrastructure_error'}}))
            return SimpleNamespace(returncode=0)
        argv = ['run', '--task', 'a2', '--policy', policy, '--results', str(self.root), '--skip-assets']
        with patch.object(sys, 'argv', argv), patch.object(run.subprocess, 'run', execute), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run.main(), 1)
        stats = json.loads((self.root/'evaluation_summary.json').read_text())
        self.assertEqual(stats['overall']['completed'], 20)
        self.assertEqual(stats['overall']['missing'], 330)
        self.assertEqual(stats['overall']['success_rate'], 0.)
        self.assertFalse(stats['complete'])

    def test_a2_finishes_every_ordinary_case_after_failures_only(self):
        from evaluation.task_suites import run_suite
        self.enterContext(patch.dict(os.environ, HB_PREVIEW_FIRST_FRAME=''))
        policy = 'ACT/a2_reference50'
        args = SimpleNamespace(n=None, pick=None, workers=1, budget_s=None)
        phases = []

        def fail_every_case(command, **kwargs):
            folder = Path(command[command.index('--out') + 1])
            rows = Path(command[command.index('--runs') + 1]).read_text().splitlines()
            phases.append(len(rows))
            for row in rows:
                self.write(folder / row.split()[2], evaluation_started=True, success=False)
            return 0

        folder = self.root / 'suite'
        cmd, = run.commands(self.tasks['a2'], 'plain', policy, folder, args)
        with patch.object(sys, 'argv', cmd[2:]), patch('evaluation.collection_install.preflight'), \
                patch.dict(sys.modules, {'evaluation.task_suites.collection_receipt':
                                         SimpleNamespace(build_receipt=lambda *_: {})}), \
                patch.object(run.subprocess, 'call', fail_every_case), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_suite.main(), 0)
        receipt = json.loads((folder/'SUMMARY.json').read_text())[policy]
        self.assertEqual(phases, [50])
        self.assertEqual(receipt['status'], 'complete')
        self.assertEqual(receipt['groups']['plain']['valid'], 50)
        self.assertEqual(receipt['groups']['plain']['success'], 0)

    def test_a2_preview_never_requires_a_score_receipt(self):
        argv = ['run', '--task', 'a2', '--policy', 'ACT/a2_reference50', '--results', str(self.root),
                '--category', 'plain', '--skip-assets']
        with patch.dict(os.environ, HB_PREVIEW_FIRST_FRAME='1', HB_OFFLINE='0'), \
                patch.object(sys, 'argv', argv), patch.object(run.subprocess, 'run') as proc, \
                contextlib.redirect_stdout(io.StringIO()):
            proc.return_value.returncode = 0
            self.assertEqual(run.main(), 0)
        self.assertFalse(list(self.root.rglob('*summary.json')))

    def test_dr_paths(self):
        env = {'HB_DR_OUT': str(self.root)}
        cmd = ['--category', 'base', '--seeds', '1']
        paths = selected_outputs(self.tasks['a10'], 'ode', cmd, env)
        self.assertEqual(paths, [self.root/'base/ode/s01'])
        cmd = ['--category', 'A', '--limit', '1', '--jobs-file', 'evaluation/a10_dr/jobs/A_350.json']
        self.assertEqual(len(selected_outputs(self.tasks['a10'], 'M/test', cmd, env)), 1)
        cmd = ['--category', 'plain', '--limit', '1']
        paths = selected_outputs(self.tasks['a5'], 'M/test', cmd, env)
        self.assertEqual(paths[0].parent, self.root/'plain/M_test')


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux C6 runner uses fcntl')
class FixedC6(unittest.TestCase):
    def test_every_case(self):
        from evaluation.task_suites.prepare_runs import select_cases
        from evaluation.runners.c6_gen_eval import suite_case
        cases = select_cases('C6', 'all')
        self.assertEqual(len(cases), 300)
        self.assertEqual({c['category'] for c in cases}, {'ordinary', 'A', 'B', 'C', 'D'})
        self.assertEqual(len({c['case_id'] for c in cases}), 300)
        self.assertEqual(len({c['scene_seed'] for c in cases}), 300)
        for i, c in enumerate(cases):
            self.assertEqual(suite_case(c['case_id'], c['scene_seed']), (c, 42+i))
        with self.assertRaises(SystemExit):
            suite_case(cases[0]['case_id'], 190000)
