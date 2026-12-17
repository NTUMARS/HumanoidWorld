"""Check G1 controller startup, loopback transport and cleanup without loading CUDA."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from humanoid_newton.teleop.sonic_agent_process import SonicAgentProcess, _engine_startup_lock
from humanoid_newton.env.robot import RobotManager, close_simulation_channels


class ChannelCleanupTest(unittest.TestCase):
    def test_both_controller_paths_close_after_the_heartbeat(self):
        from sonic_upper_body import SonicUpperBody
        for cls, method in ((RobotManager, 'stop'), (SonicUpperBody, 'close')):
            with self.subTest(controller=cls.__name__):
                manager = cls.__new__(cls)
                manager.stopping, manager.heartbeat, manager.debug = Mock(), Mock(), Mock()
                manager.heartbeat.is_alive.side_effect = [True, False, False, False]
                manager.process = manager.socket = manager.context = manager._lowstate_relay = None
                reader = Mock()
                reader.Close.side_effect = lambda: manager.heartbeat.join.assert_called_once()
                manager.bridge = SimpleNamespace(inspire_hand_cmd_suber=reader)
                getattr(manager, method)()
                getattr(manager, method)()
                reader.Close.assert_called_once_with()

    def test_close_handles_once_even_if_a_reader_fails(self):
        reader, hand, writer = Mock(), Mock(), Mock()
        bridge = SimpleNamespace(low_cmd_suber=reader, inspire_hand_cmd_suber=hand, low_state_puber=writer)
        hand.Close.side_effect = RuntimeError('reader failed')
        with self.assertRaisesRegex(RuntimeError, 'reader failed'):
            close_simulation_channels(bridge)
        close_simulation_channels(bridge)
        for endpoint in (reader, hand, writer):
            endpoint.Close.assert_called_once_with()

    def test_latest_reader_has_already_closed_the_stock_subscriber(self):
        writer = Mock()
        bridge = SimpleNamespace(low_cmd_suber=None, low_state_puber=writer)
        close_simulation_channels(bridge)
        self.assertIsNone(bridge.low_state_puber)
        writer.Close.assert_called_once_with()


class RelayTest(unittest.TestCase):
    def test_trolley_pins_the_shipped_relay(self):
        runners = Path(__file__).resolve().parent / 'runners'
        digest = hashlib.sha256((runners / 'lowstate_relay.py').read_bytes()).hexdigest()
        profile = (runners / 'trolley_substeps2_lowstate_relay.py').read_text()
        self.assertIn(f"EXPECTED_RELAY_SHA='{digest}'", profile.splitlines())

    def test_late_metrics_storage_cannot_block_live_heartbeats(self):
        import lowstate_relay as relay
        channel, factory, wire = Mock(), Mock(), Mock()
        publisher = factory.ChannelPublisher.return_value
        payload = b'unchanged state'
        channel.recv.side_effect = [b'S' + payload, b'QUIT']
        message = wire.LowState_.deserialize.return_value
        message.serialize.return_value = payload
        modules = {'unitree_sdk2py.core.channel': factory, 'unitree_sdk2py.idl.unitree_hg.msg.dds_': wire}
        clock = Mock()
        clock.monotonic.side_effect = iter(range(100))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'metrics.json'
            publisher.Close.side_effect = lambda: self.assertFalse(path.exists())
            with patch.dict(sys.modules, modules), patch.object(relay, 'time', clock), \
                    patch.object(relay.socket, 'socket', return_value=channel), \
                    patch.object(relay.select, 'select', side_effect=[([channel], [], []), ([], [], []),
                                                                      ([channel], [], [])]):
                relay.relay_child(5, 135, os.getppid(), path)
            self.assertEqual(publisher.Write.call_count, 2)
            publisher.Write.assert_called_with(message)
            publisher.Close.assert_called_once_with()
            channel.close.assert_called_once_with()
            metrics = json.loads(path.read_text())
            self.assertEqual((metrics['received'], metrics['published']), (1, 2))
            self.assertEqual(metrics['latest_sha256'], hashlib.sha256(payload).hexdigest())

    def robot(self, domain):
        robot = RobotManager.__new__(RobotManager)
        robot.dds_domain = domain
        robot.controller_dir = Path('controller')
        robot.bridge = SimpleNamespace(low_state_puber=SimpleNamespace(Write=Mock()))
        robot._lowstate_relay = None
        return robot

    @patch.dict(os.environ, HB_G1_LOOPBACK_RELAY='1')
    @patch('lowstate_relay.LowStateRelay')
    def test_one_simulation_writer_per_bridge(self, make):
        robot = self.robot(135)
        robot._connect_loopback_relay()
        robot._connect_loopback_relay()
        make.assert_called_once_with(135, robot.controller_dir)
        self.assertIs(robot.bridge.low_state_puber.Write, make.return_value.write)
        self.assertIs(robot._lowstate_relay, make.return_value)
        other = self.robot(135)
        other.bridge._simulation_lowstate_relay = Mock()
        other._connect_loopback_relay()
        self.assertIsNone(other._lowstate_relay)
        self.robot(0)._connect_loopback_relay()
        self.robot(200)._connect_loopback_relay()
        make.assert_called_once()

    @patch.dict(os.environ, HB_G1_LOOPBACK_RELAY='0')
    @patch('lowstate_relay.LowStateRelay')
    def test_non_evaluation_bridge_is_untouched(self, make):
        robot = self.robot(130)
        robot._connect_loopback_relay()
        make.assert_not_called()
        self.assertIsNone(robot._lowstate_relay)


class EngineGuardTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.deploy = Path(folder.name)
        self.models = {k: self.deploy/f'model_{k}.onnx' for k in ('encoder', 'decoder', 'planner')}
        self.engines = [self.deploy/f'{prefix}_model_{k}.trt'
                        for k, prefix in [('encoder', 'encoder'), ('decoder', 'policy'), ('planner', 'planner')]]

    def guard(self):
        guard, missing = _engine_startup_lock(self.deploy, self.models)
        self.addCleanup(guard.close)
        return guard, missing

    def test_cold_writer_excludes_readers_until_ready(self):
        self.engines[0].write_bytes(b'a' * 64)
        guard, missing = self.guard()
        self.assertEqual(set(missing), {p.name for p in self.models.values()})
        for path in self.engines:
            path.write_bytes(b'a' * 65)
        with Path(guard.name).open('r') as reader:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
            process = SonicAgentProcess.__new__(SonicAgentProcess)
            process._startup_guard = guard
            with patch.object(fcntl, 'flock', wraps=fcntl.flock) as flock:
                process._release_startup_lock()
                process._release_startup_lock()
                flock.assert_called_once_with(guard, fcntl.LOCK_UN)
            self.assertTrue(guard.closed)
            fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)

    def test_warm_starts_share_a_lock(self):
        for path in self.engines:
            path.write_bytes(b'a' * 65)
        guard, missing = self.guard()
        self.assertFalse(missing)
        with Path(guard.name).open('r+') as peer:
            fcntl.flock(peer, fcntl.LOCK_SH | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                fcntl.flock(peer, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_unrelated_engine_cannot_satisfy_the_controller(self):
        for path in self.engines[:2]:
            path.write_bytes(b'a' * 65)
        (self.deploy/'other_model_planner.trt').write_bytes(b'a' * 65)
        _, missing = self.guard()
        self.assertEqual(missing, ['model_planner.onnx'])
