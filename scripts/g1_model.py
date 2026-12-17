"""Select a published G1 checkpoint. Download only on an explicit --fetch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "evaluation/assets/g1-models.lock.json"


def verify(path, record):
    if not path.is_file() or path.stat().st_size != record["size"]:
        raise ValueError(f"Missing or wrong size: {path}")
    if "sha256" in record:
        digest = hashlib.sha256()
        expected = record["sha256"]
    else:
        digest = hashlib.sha1(b"blob %d\0" % record["size"])
        expected = record["git_blob"]
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Wrong digest: {path}")


def materialize(source, path, record, fetch, local):
    if path.exists() or path.is_symlink():
        if path.is_symlink():
            raise ValueError(f"Unexpected link: {path}")
        verify(path, record)
        return
    if not fetch:
        raise ValueError(f"Missing {path}. Use --fetch first.")
    if local is not None:
        origin = local / source["repo"] / source["filename"]
    else:
        from huggingface_hub import hf_hub_download
        origin = Path(hf_hub_download(repo_id=source["repo"], filename=source["filename"],
                                      revision=source["revision"], cache_dir=str(ROOT / "cache/g1_models/hub")))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "part"
        shutil.copyfile(origin, stage)
        verify(stage, record)
        try:
            os.link(stage, path)
        except FileExistsError:
            verify(path, record)


def provision(group, entry, fetch=False, local=None):
    base = ROOT / "checkpoints" / group["family"]
    downloads = [(group, entry, base / entry["name"])]
    if "shared" in group:
        s = group["shared"]
        downloads.append((s, s, base / s.get("local", s["folder"])))
    for src, selection, target in downloads:
        for name, record in selection["files"].items():
            path = target / name
            if not path.resolve().is_relative_to(ROOT):
                raise ValueError(f"Checkpoint path escapes the repository: {path}")
            materialize(dict(repo=src["repo"], revision=src["revision"],
                             filename=(selection["folder"] + "/" + name).lstrip("/")), path, record, fetch, local)


def probe(task, policy):
    """Request one prediction using the selected task's instruction and synthetic observations."""
    import numpy as np
    import yaml
    sys.path.insert(0, str(ROOT / "evaluation"))
    from bench_policy import synthetic_request
    from policy_client import PolicyClient, missing_files, resolve_policy
    spec = yaml.safe_load((ROOT / "evaluation/tasks/g1" / (task + ".yaml")).read_bytes())
    text = spec.get("task_text")
    if not text and spec.get("task_config"):
        text = yaml.safe_load((ROOT / spec["task_config"]).read_bytes()).get("instruction")
    if not text:
        raise ValueError(f"No instruction for {task}")
    cfg = resolve_policy(policy)
    if missing_files(cfg):
        raise ValueError(f"Missing interpreter or checkpoint: {missing_files(cfg)}")
    cache = ROOT / "cache/g1_local"
    out = ROOT / "results/g1_probes"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("HF_TOKEN", "HF_TOKEN_PATH", "HUGGING_FACE_HUB_TOKEN", "HB_POLICY_SERVER_DIR", "HB_PREVIEW_FIRST_FRAME"):
        os.environ.pop(name, None)
    os.environ.update(HOME=str(cache / "home"), XDG_CACHE_HOME=str(cache / "xdg"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    output = Path(tempfile.mkdtemp(prefix=task + "-", dir=out))
    client = PolicyClient(output, policy=policy, task=" ".join(text.split()), device="cuda:0")
    try:
        request = synthetic_request(76, int(client.report.get("video_frames") or 0))
        meta, arrays = client.predict(frame=0, history_frame=0, seed=1000, **request)
        action = arrays["action"]
        if action.shape != (40, 76) or not np.isfinite(action).all() or not 1 <= meta["execution_steps"] <= 40:
            raise ValueError("Invalid G1 response shape, execution length or values")
        result = dict(task=task, policy=policy, type="synthetic_inference", shape=list(action.shape),
                      execution_steps=meta["execution_steps"], finite=True)
        (output / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    finally:
        client.close()


def main(argv=None):
    lock = json.loads(LOCK.read_text(encoding="utf-8"))["families"]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=lock)
    p.add_argument("--task")
    p.add_argument("--list", action="store_true")
    p.add_argument("--fetch", action="store_true", help="Install selected weights, verify existing files")
    p.add_argument("--from-dir", type=Path, help="Read local snapshots at DIR/owner/repo/ instead of the Hub")
    p.add_argument("--check", action="store_true", help="Verify all selected weight files")
    p.add_argument("--probe", action="store_true", help="Make a single inference with synthetic inputs")
    p.add_argument("--run", action="store_true", help="Forward arguments after -- to scripts/g1.sh")
    p.add_argument("args", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if a.list:
        for key, group in lock.items():
            if a.model and key != a.model:
                continue
            for task, entry in group["tasks"].items():
                print(key, task, group["family"] + "/" + entry["name"],
                      sum(x["size"] for x in entry["files"].values()), "bytes")
        return 0
    if not a.model or not a.task or not any((a.fetch, a.run, a.check, a.probe)):
        p.error("Use --list or select --model, --task and --fetch, --check, --probe or --run")
    group = lock[a.model]
    entry = group["tasks"].get(a.task)
    if entry is None:
        p.error(f"No registered {a.model} weights for {a.task}. See --list.")
    if a.from_dir and not a.fetch:
        p.error("--from-dir requires --fetch")
    options = a.args[1:] if a.args[:1] == ["--"] else a.args
    if options and not a.run:
        p.error("Pass additional evaluation options only with --run")
    if any(x.split("=")[0] in {"--policy", "--policy-map", "--task", "--robot", "--all"} for x in options):
        p.error("The selected task and policy cannot be overridden")
    # Preserve an existing Hub login when redirecting caches into the checkout.
    if a.fetch and not a.from_dir and not os.environ.get("HF_HOME"):
        default_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"
        os.environ.setdefault("HF_TOKEN_PATH", str(default_home / "token"))
    os.environ.setdefault("HF_HOME", str(ROOT / "cache/g1_models"))
    os.environ.setdefault("HF_XET_CACHE", str(ROOT / "cache/g1_models/xet"))
    policy = group["family"] + "/" + entry["name"]
    print(a.task, policy, group["repo"], group["revision"], flush=True)
    try:
        provision(group, entry, a.fetch, a.from_dir)
    except (OSError, ValueError, ImportError, RuntimeError) as e:
        p.error(str(e))
    print("Checkpoint verified.", flush=True)
    if a.probe:
        probe(a.task, policy)
    if a.run:
        return subprocess.call(["bash", str(ROOT / "scripts/g1.sh"), "--task", a.task,
                                "--policy", policy, *options], cwd=ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
