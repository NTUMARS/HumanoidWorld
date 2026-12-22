"""Offline CPU tests for scripts/g1_bundle.py. No third-party modules required."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import g1_bundle as bundle


class TestG1Bundle(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "source"
        self.clone = self.base / "restored"
        self.hub = self.base / "snapshot"
        self.include = self.base / "include.txt"
        self.include.write_text("# Explicit selection\nassets/demo\n\nassets/demo/a.bin\n", encoding="ascii")
        (self.root / "assets/demo/empty").mkdir(parents=True)
        self.name = "assets/demo/a.bin"
        self.file = self.root / self.name
        self.file.write_bytes(b"immutable payload" * 400)
        self.file.chmod(0o755)
        self.index = self.hub / bundle.INDEX
        self.payload = self.hub / "payload" / self.name

    def command(self, verb, *extra, ok=True):
        argv = [verb, "--bundle", str(self.hub)]
        if verb == "create":
            argv.extend(["--include", str(self.include), "--root", str(self.root)])
        if verb == "install":
            argv.extend(["--root", str(self.clone)])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = bundle.main([*argv, *map(str, extra)])
        self.assertEqual(code, 0 if ok else 1, (out.getvalue(), err.getvalue()))
        return json.loads(out.getvalue()) if ok else err.getvalue()

    def end_to_end(self, *opts):
        self.command("create", *opts, "--notes", "test")
        self.assertEqual(self.command("create", *opts, "--notes", "test")["added"], 0)
        self.command("check")
        self.command("check", "--root", self.clone)
        self.assertFalse(self.clone.exists())
        self.command("install", *opts)
        self.command("check", "--root", self.clone)
        self.assertEqual(self.command("install", *opts)["added"], 0)
        self.assertTrue((self.clone / "assets/demo/empty").is_dir())
        self.assertEqual((self.clone / self.name).read_bytes(), self.file.read_bytes())
        self.assertEqual(bundle.mode(self.clone / self.name), bundle.mode(self.file))

    def test_copy_and_repeat(self):
        self.end_to_end()
        self.assertFalse(self.file.samefile(self.payload))
        self.assertFalse((self.clone / self.name).samefile(self.payload))
        previous = self.index.read_bytes()
        self.file.write_bytes(b"changed")
        self.command("create", ok=False)
        self.assertEqual(self.index.read_bytes(), previous)
        before = (self.clone / self.name).read_bytes()
        self.assertEqual(before, self.payload.read_bytes())

    def test_link_and_repeat(self):
        stamp = self.file.stat().st_mtime_ns
        original_mode = bundle.mode(self.file)
        self.end_to_end("--link")
        self.assertTrue(self.file.samefile(self.payload))
        self.assertTrue(self.payload.samefile(self.clone / self.name))
        self.assertEqual(self.file.stat().st_mtime_ns, stamp)
        self.assertEqual(bundle.mode(self.file), original_mode)

    def test_cross_device_fallback(self):
        with mock.patch.object(os, "link", side_effect=OSError(errno.EXDEV, "cross-device")):
            self.end_to_end("--link")
        self.assertFalse(self.file.samefile(self.payload))
        self.assertFalse((self.clone / self.name).samefile(self.payload))

    def test_mismatched_file_preserved(self):
        self.command("create")
        dest = self.clone / self.name
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"local edits")
        self.command("install", ok=False)
        self.assertEqual(dest.read_bytes(), b"local edits")
        self.command("check", "--root", self.clone, ok=False)

    def test_lfs_only_matching_pointer_can_be_replaced(self):
        self.command("create")
        data = self.file.read_bytes()
        dest = self.clone / self.name
        dest.parent.mkdir(parents=True)
        correct = (bundle.LFS + b"\noid sha256:" + hashlib.sha256(data).hexdigest().encode("ascii")
                   + b"\nsize " + str(len(data)).encode("ascii") + b"\n")
        for bad in (correct + b"extra", correct.replace(b"size ", b"size 0"),
                    correct.replace(b"oid sha256:", b"oid sha256:0"), correct.replace(b"\n", b"\r\n")):
            dest.write_bytes(bad)
            self.command("install", ok=False)
            self.assertEqual(dest.read_bytes(), bad)
        dest.write_bytes(correct)
        self.command("check", "--root", self.clone, ok=False)
        self.assertEqual(dest.read_bytes(), correct)
        self.command("install")
        self.assertEqual(dest.read_bytes(), data)

    def test_reject_pointer_payload_and_private_data(self):
        for body in (bundle.LFS + b"\n", b"-----BEGIN " + b"PRIVATE KEY-----",
                     b"hf_" + b"Z" * 30):
            self.file.write_bytes(body)
            self.command("create", ok=False)
            self.assertFalse(self.index.exists())
            self.assertFalse(self.payload.exists())

    def test_no_publish_when_source_corrupt(self):
        (self.file.parent / "b").write_text("untouched")
        self.command("create")
        (self.payload.parent / "b").write_text("corrupted")
        self.command("check", ok=False)
        self.command("install", ok=False)
        self.assertFalse((self.clone / self.name).exists())

    def test_invalid_paths(self):
        for path in (".", "/", "cache", "../secrets", "assets/../abc", "a//b", "C:/temp", "a:b",
                     ".netrc", ".git/config", ".env.prod", "temp/.venv_sim/bin", "foo/.cache/huggingface",
                     "cache/hub/datasets--org--repo", "auth_token.txt", "credentials.json", "tmp/secret.json",
                     "assets/caf\u00e9", "configs/test/key.pem", "test/.ssh/id_rsa"):
            self.include.write_text(path, encoding="utf-8")
            self.command("create", ok=False)
        self.assertFalse(self.index.exists())

    def test_bad_manifest_cannot_write_outside(self):
        self.command("create")
        doc = json.loads(self.index.read_bytes())
        doc["files"]["../escaped"] = doc["files"][self.name]
        self.index.write_text(json.dumps(doc))
        self.command("install", ok=False)
        self.assertFalse((self.base / "escaped").exists())

    def test_link_graph(self):
        files = {
            "files/bin": dict(type="directory", mode=0o755),
            "files/bin/python": bundle.link_record("files/bin/python", "python3"),
            "files/bin/python3": bundle.link_record("files/bin/python3", "../lib/runtime"),
            "files/lib/runtime": dict(type="file", size_bytes=1, sha256="0" * 64, mode=0o755),
        }
        _, aliases = bundle.validate(files)
        self.assertEqual(aliases["files/bin/python3"], "files/lib/runtime")
        for target in ("/outside", "../../..", "nested/../../secret", "C:\\Users"):
            with self.assertRaises(ValueError):
                bundle.link_record("files/bin/test", target)
        for target in ("python", "python3", "../bin", "../missing"):
            files["files/bin/python3"] = bundle.link_record("files/bin/python3", target)
            with self.assertRaises(ValueError):
                bundle.validate(files)

    def test_cache_alias_validation(self):
        hub = self.base / "trusted"
        path = hub / "datasets--test--assets" / "blobs" / ("a" * 64)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"immutable")
        self.assertEqual(bundle.blob(path, (hub,)), path)
        for other in (self.file, self.base / "other"):
            with self.assertRaises((OSError, ValueError)):
                bundle.blob(other, (hub,))

    def make_link(self, target, path):
        try:
            path.symlink_to(target, target_is_directory=Path(target).is_dir())
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("This Windows user cannot create symbolic links")
            raise

    def test_symlink_roundtrip_and_escape(self):
        alias = self.file.parent / "empty" / "link"
        self.make_link("../a.bin", alias)
        self.end_to_end()
        result = self.clone / "assets/demo/empty/link"
        self.assertTrue(result.is_symlink())
        self.assertEqual(result.read_bytes(), self.file.read_bytes())
        alias.unlink()
        self.make_link(str(self.include), alias)
        self.command("create", ok=False)

    def test_reject_existing_parent_link(self):
        self.command("create")
        self.clone.mkdir()
        self.make_link(self.root / "assets", self.clone / "assets")
        self.command("install", ok=False)

    def test_hub_snapshot_symlink(self):
        hub = self.base / "trusted"
        path = hub / "datasets--test--assets" / "blobs" / ("b" * 64)
        path.parent.mkdir(parents=True)
        self.command("create")
        self.payload.rename(path)
        self.make_link(path, self.payload)
        self.command("check", ok=False)
        self.command("install", "--hf-cache", hub)
        self.assertFalse((self.clone / self.name).is_symlink())
        self.assertEqual((self.clone / self.name).read_bytes(), self.file.read_bytes())

    def native_checkout(self):
        """The trusted code tree, the downloaded asset library and the destination are separate."""
        patch = mock.patch.object(bundle, "ROOT", self.root)
        patch.start()
        self.addCleanup(patch.stop)
        self.layout = self.root / bundle.LAYOUT
        self.layout.parent.mkdir(parents=True)
        self.native = self.hub / "assets/tasks" / self.name
        self.native.parent.mkdir(parents=True)
        self.native.write_bytes(self.file.read_bytes())
        self.write_layout({"a": [self.name], "runtime_g1": []})
        # The supplement of an extended snapshot: stored at its checkout path, installed without --base-only.
        self.extra_name = "cache/g1_sources/tool"
        self.extra = self.hub / self.extra_name
        self.extra.parent.mkdir(parents=True)
        self.extra.write_bytes(b"test executable")
        (self.root / bundle.EXTRAS).write_text(json.dumps({"files": {self.extra_name: {"mode": 0o755}}}))

    def write_layout(self, tasks, sources=None, **extra):
        doc = dict(schema_version=3, repository=dict(id="org/library", type="dataset"),
                   default_prefix="assets/tasks/", sources=sources or {}, tasks=tasks, **extra)
        self.layout.write_text(json.dumps(doc))

    def test_native_checkout(self):
        self.native_checkout()
        # The library may hold files no task uses. Only the layout's paths are installed.
        (self.hub / "README.md").write_text("dataset card")
        self.assertEqual(self.command("check")["files"], 2)
        self.assertEqual(self.command("check", "--base-only")["files"], 1)
        self.assertEqual(self.command("install")["added"], 2)
        self.command("check", "--root", self.clone)
        result = self.command("install")
        self.assertEqual((result["added"], result["kept"]), (0, 2))
        for path, bits in ((self.native, 0o644), (self.extra, 0o755)):
            installed = self.clone / (self.name if path == self.native else self.extra_name)
            self.assertEqual(installed.read_bytes(), path.read_bytes())
            self.assertFalse(installed.samefile(path))
            if os.name != "nt":
                self.assertEqual(bundle.mode(installed), bits)
        self.assertFalse((self.clone / "README.md").exists())
        self.assertFalse(self.index.exists())

    def test_native_no_revision_or_checksum(self):
        """Whatever the library holds now is installed; a file of another size replaces the old one."""
        self.native_checkout()
        self.command("install", "--base-only")
        self.native.write_bytes(b"updated upstream")
        self.command("check", "--base-only", "--root", self.clone, ok=False)
        self.assertEqual(self.command("install", "--base-only")["added"], 1)
        self.assertEqual((self.clone / self.name).read_bytes(), b"updated upstream")
        self.command("check", "--base-only", "--root", self.clone)
        # Same size, other content: still noticed and replaced.
        self.native.write_bytes(b"UPDATED UPSTREAM")
        self.command("check", "--base-only", "--root", self.clone, ok=False)
        self.assertEqual(self.command("install", "--base-only")["added"], 1)
        self.assertEqual((self.clone / self.name).read_bytes(), b"UPDATED UPSTREAM")
        big = self.native.with_name("big.bin")
        data = bytearray(3 * bundle.SAMPLE + 5)
        big.write_bytes(data)
        with mock.patch.object(bundle, "SAME_FULL", 1024):
            name = self.name.rsplit("/", 1)[0] + "/big.bin"
            self.write_layout({"a": [self.name, name]})
            self.command("install", "--base-only")
            data[len(data) // 2] = 1  # a change in the sampled middle MiB
            big.write_bytes(data)
            self.assertEqual(self.command("install", "--base-only")["added"], 1)

    def test_native_shared_source(self):
        """Two checkout paths with the same content read one stored copy of the library."""
        self.native_checkout()
        stored = self.hub / "objects/001_shared.usdz"
        stored.parent.mkdir(parents=True)
        self.native.rename(stored)
        sources = {self.name: "objects/001_shared.usdz", "assets/copy/item.usdz": "objects/001_shared.usdz"}
        self.write_layout({"a": [self.name], "b": ["assets/copy/item.usdz"]}, sources)
        self.assertEqual(self.command("install", "--base-only")["added"], 2)
        for name in sources:
            self.assertEqual((self.clone / name).read_bytes(), stored.read_bytes())
        self.command("check", "--base-only", "--root", self.clone)
        sources[self.name] = "../outside"
        self.write_layout({"a": [self.name]}, sources)
        self.command("check", "--base-only", ok=False)

    def test_native_archive_member(self):
        """A file stored inside a library archive (an environment .usdz) is extracted to its checkout path."""
        import zipfile
        self.native_checkout()
        archive = self.hub / "assets/environments/001_room/gaussian.usdz"
        archive.parent.mkdir(parents=True)
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("default.usda", b"#usda 1.0\n")
            zf.writestr("gaussians_0000.usdc", b"PXR-USDC chunk")
        names = {"assets/scenes/room/gs/default.usda": "default.usda",
                 "assets/scenes/room/gs/gaussians_0000.usdc": "gaussians_0000.usdc"}
        members = {n: ["assets/environments/001_room/gaussian.usdz", m] for n, m in names.items()}
        self.write_layout({"a": [self.name, *names]}, members=members)
        self.assertEqual(self.command("install", "--base-only")["added"], 3)
        with zipfile.ZipFile(archive) as zf:
            for name, member in names.items():
                self.assertEqual((self.clone / name).read_bytes(), zf.read(member))
        self.command("check", "--base-only", "--root", self.clone)
        self.assertEqual(self.command("install", "--base-only")["kept"], 3)
        members[next(iter(names))][1] = "missing.usdc"
        self.write_layout({"a": [self.name, *names]}, members=members)
        self.assertIn("no member missing.usdc", self.command("check", "--base-only", ok=False))

    def test_native_missing_or_pointer_in_library(self):
        self.native_checkout()
        good = self.native.read_bytes()
        self.native.write_bytes(bundle.LFS + b"\noid sha256:" + b"0" * 64 + b"\nsize 1\n")
        self.assertIn("git lfs pull", self.command("install", ok=False))
        self.assertFalse((self.clone / self.name).exists())
        self.native.unlink()
        self.command("install", ok=False)
        self.native.write_bytes(good)
        self.command("install")

    def test_native_replaces_checkout_pointer(self):
        self.native_checkout()
        target = self.clone / self.name
        target.parent.mkdir(parents=True)
        target.write_bytes(bundle.LFS + b"\noid sha256:" + b"1" * 64 + b"\nsize 6800\n")
        self.command("check", "--base-only", "--root", self.clone, ok=False)
        self.assertEqual(self.command("install", "--base-only")["added"], 1)
        self.assertEqual(target.read_bytes(), self.native.read_bytes())
        self.extra.unlink()
        self.assertIn(self.extra_name, self.command("install", ok=False))

    def test_native_layout_only_from_code(self):
        self.native_checkout()
        raw = self.layout.read_bytes()
        fake = self.hub / bundle.LAYOUT
        fake.parent.mkdir(parents=True)
        fake.write_bytes(raw)
        self.layout.unlink()
        self.command("install", ok=False)
        copy = self.base / "untrusted.json"
        copy.write_bytes(raw)
        self.make_link(copy, self.layout)
        self.command("install", ok=False)
        self.layout.unlink()
        for doc in ({"schema_version": 1, "tasks": {}}, {"schema_version": 3, "default_prefix": "t/", "tasks": {}},
                    {"schema_version": 3, "default_prefix": "t/", "tasks": {"a": ["../escape"]}},
                    {"schema_version": 2, "tasks": {"a": ["x"]}}):
            self.layout.write_text(json.dumps(doc))
            self.command("install", ok=False)
        self.assertFalse((self.clone / self.name).exists())

    def test_native_release_inventory(self):
        if not (bundle.ROOT / bundle.LAYOUT).is_file():
            self.skipTest("Run in a HumanoidWorld release to include its inventory")
        layout = bundle.library_layout()
        doc = json.loads((bundle.ROOT / bundle.LAYOUT).read_bytes())
        self.assertEqual(set(layout), set().union(*doc["tasks"].values()))
        self.assertNotIn("revision", doc["repository"])
        for name, source in layout.items():
            expected = (tuple(doc["members"][name]) if name in doc["members"]
                        else doc["sources"].get(name, doc["default_prefix"] + name))
            self.assertEqual(source, expected)

    def test_runtime_inventory(self):
        path = Path(__file__).resolve().parents[2] / "assets/runtime_distribution.json"
        if not path.is_file():
            self.skipTest("Run inside the release to include its runtime inventory")
        data = json.loads(path.read_bytes())
        files = {name: dict(rec, type="file") for b in data["bundles"] for name, rec in b["files"].items()}
        files.update({name: bundle.link_record(name, link) for b in data["bundles"]
                      for name, link in b.get("symlinks", {}).items()})
        bundle.validate(files)


if __name__ == "__main__":
    unittest.main()
