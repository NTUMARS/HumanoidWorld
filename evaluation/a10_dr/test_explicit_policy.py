"""CPU-only checks. Run python -m unittest evaluation.a10_dr.test_explicit_policy."""
from contextlib import nullcontext
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

from evaluation.a10_dr import dr_fast as dr
from evaluation.hb_eval import summary


class ExplicitPolicy(unittest.TestCase):
    def test_server_and_rollout(self):
        for name in ('ode', 'ODEMLP/a10v3_b512_s5000', 'MyPolicy/demo', 'My_Policy/x__y.v2-1'):
            with self.subTest(name=name):
                policy = dr.MODELS.get(name, name)
                key = 'ode' if policy == dr.MODELS['ode'] else name.replace('/', '~')
                self.assertEqual(dr.policy_and_key(name), (policy, key))
                with patch.multiple(dr, SERVERS=Path('srv'), OUT=Path('work'), job_category='base', create=True), \
                        patch.object(dr, 'lease_domain', return_value=(121, MagicMock())), \
                        patch.object(dr, 'claim_rollout', return_value=nullcontext()), \
                        patch.object(dr, 'policy_server', return_value=nullcontext(Path('ipc'))) as server, \
                        patch.object(dr, 'launch_rollout', return_value=0) as launch, patch.object(dr, 'log'), \
                        patch.object(Path, 'is_symlink', return_value=False), \
                        patch.object(Path, 'read_text', return_value='{"instruction":"test","status":"completed"}'), \
                        patch.object(Path, 'exists', return_value=False), patch.object(Path, 'is_file', return_value=True):
                    with dr.start_server(name, 0) as directory:
                        dr.run_one(name, directory, ('s01', 42, Path('config.json')), 0)
                server.assert_called_once_with(key, policy, 'test', 0, Path('srv/base'))
                cmd, env, _, logfile, _ = launch.call_args.args
                self.assertEqual(logfile, Path('work/base') / key / 's01.log')
                self.assertEqual(cmd[cmd.index('--policy') + 1], policy)
                self.assertEqual(env['HB_POLICY_SERVER_DIR'], str(directory))

    def test_reject_before_start(self):
        for bad in ('/abc', 'X/', 'A/..', '../test', 'a/b/c', 'a/b~c', r'A/..\x', 'A/ x', 'ode,../bad'):
            with self.subTest(bad=bad), patch.object(dr, 'start_server') as launch, \
                    patch.object(sys, 'argv', ['dr_fast', '--category', 'base', '--models', bad]), \
                    patch.object(sys, 'stderr', io.StringIO()), self.assertRaises(SystemExit) as exc:
                dr.main()
            self.assertEqual(exc.exception.code, 2)
            launch.assert_not_called()
        with patch.object(Path, 'is_symlink', return_value=True), self.assertRaises(ValueError):
            dr.output_path(Path('work'), 'base', 'MyPolicy~demo')

    def test_summary(self):
        paths = [Path('work/a10/base') / k / 's01/policy_result.json'
                 for k in ('ode', 'My_Policy~x__y.v2-1')]
        tasks = {'a10': {'runner': {'kind': 'a10_dr', 'plain': {'category': 'base'}},
                                'policies': dr.MODELS}}
        with patch.object(Path, 'glob', side_effect=[[], paths]), \
                patch.object(Path, 'read_text', return_value=json.dumps(dict(status='completed'))), \
                patch.object(summary, '_a10_rule', return_value=lambda _: True):
            cells = summary.collect(Path('.'), tasks)
        self.assertEqual(len(cells), 2)
        for policy in (dr.MODELS['ode'], 'My_Policy/x__y.v2-1'):
            self.assertEqual(cells['a10', policy, 'plain']['success'], 1)


if __name__ == '__main__':
    unittest.main()
