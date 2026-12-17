"""Offline contract and integrity checks. No model code, network or GPU is required."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from evaluation.task_suites.checkpoint_files import checkpoint_sha256
from scripts import g1_model as m


class PublishedModels(unittest.TestCase):
    def test_all_registrations(self):
        families = json.loads(m.LOCK.read_bytes())["families"]
        self.assertEqual({k: len(d["tasks"]) for k, d in families.items()},
                         {"ode": 11, "groot": 16, "psi0": 16, "act": 5, "flash": 5, "fastwam": 14})
        for name, group in families.items():
            family = group["family"]
            deploy = yaml.safe_load((m.ROOT / "evaluation/policy" / family / "deploy.yml").read_bytes())
            self.assertEqual(deploy["action_space"], "sonic_dfx6")
            for task, entry in group["tasks"].items():
                with self.subTest(model=name, task=task):
                    self.assertNotEqual(task, "a26")
                    self.assertTrue((m.ROOT / "evaluation/tasks/g1" / (task + ".yaml")).is_file())
                    cfg = deploy["checkpoints"][entry["name"]]
                    path = cfg["path"] if isinstance(cfg, dict) else cfg
                    self.assertEqual(path, "checkpoints/" + family + "/" + entry["name"])
                    if isinstance(cfg, dict) and name in ("groot", "psi0", "fastwam"):
                        self.assertEqual(cfg["task_id"], task)
                    for file, rec in entry["files"].items():
                        self.assertEqual(file.removeprefix("text_embeddings/"), Path(file).name)
                        self.assertGreater(rec["size"], 0)
                        self.assertRegex(rec.get("sha256", rec.get("git_blob")), r"^([0-9a-f]{40}|[0-9a-f]{64})$")

    def test_forward_and_reject(self):
        with patch.object(m, "provision"), patch.object(m.subprocess, "call", return_value=0) as launch, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                m.main(["--task", "a2", "--model", "groot", "--run"])
            launch.assert_not_called()
            m.main(["--model", "ode", "--task", "a10", "--run", "--", "--category", "plain", "--n", "1"])
            self.assertEqual(launch.call_args.args[0][2:], ["--task", "a10", "--policy",
                             "ODEMLP/a10v3_b512_s5000", "--category", "plain", "--n", "1"])

    def test_local_source_and_existing_file(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(m, "ROOT", Path(temp)):
            path = Path(temp) / "input/task/v"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"yes")
            record = {"size": 3, "git_blob": hashlib.sha1(b"blob 3\0yes").hexdigest()}
            family = {"family": "test", "repo": "input", "revision": "pin"}
            task = {"name": "unit", "folder": "task", "files": {"v": record}}
            m.provision(family, task, True, Path(temp))
            m.provision(family, task)
            target = Path(temp) / "checkpoints/test/unit/v"
            target.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                m.provision(family, task, True, Path(temp))
            self.assertEqual(target.read_bytes(), b"bad")

    def test_weight_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("model.pt", "model.safetensors"):
                p = root / name
                p.write_bytes(b"data")
                self.assertEqual(checkpoint_sha256(root), hashlib.sha256(b"data").hexdigest())
                p.unlink()
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}))
            with self.assertRaises(ValueError):
                checkpoint_sha256(root)
            for name in ("a", "b"):
                (root / (name + ".safetensors")).write_bytes(name.encode())
            before = checkpoint_sha256(root)
            (root / "a.safetensors").write_bytes(b"c")
            self.assertNotEqual(before, checkpoint_sha256(root))
            index.write_text(json.dumps({"weight_map": {"a": "../a.safetensors"}}))
            with self.assertRaises(ValueError):
                checkpoint_sha256(root)
