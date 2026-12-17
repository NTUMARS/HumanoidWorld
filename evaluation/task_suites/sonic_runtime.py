"""Preflight and provenance for the benchmark's delivered SONIC controller."""
import hashlib
import json
import os
from pathlib import Path

from humanoid_newton.teleop.sonic_agent_process import REPO_ROOT

STANDARD_SONIC = (REPO_ROOT / "whole_body_controller/gear_sonic_deploy/target/release/g1_deploy_onnx_ref")


def require_standard_sonic():
    if os.environ.get("SONIC_DEPLOY_BINARY"):
        raise ValueError("Unset SONIC_DEPLOY_BINARY to evaluate with the standard project SONIC")
    if not STANDARD_SONIC.is_file() or not os.access(STANDARD_SONIC, os.X_OK):
        raise FileNotFoundError(f"Install the standard project SONIC executable at {STANDARD_SONIC}")
    return STANDARD_SONIC.resolve()


def controller_receipt(robot):
    expected = require_standard_sonic()
    agent = robot.process
    launch = json.loads((agent.directory / "launch.json").read_text())
    actual = Path(f"/proc/{agent.process.pid}/exe").resolve(strict=True)
    if actual != expected or Path(launch["command"][0]).resolve() != expected:
        raise RuntimeError(f"Expected stock SONIC at {expected}, found {actual}")
    if launch["interface"] != "lo":
        raise RuntimeError("Benchmark evaluation requires loopback SONIC")
    with actual.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(binary=str(actual), binary_sha256=digest, interface=launch["interface"],
                dds_domain=launch["dds_domain"], zmq_out_port=launch["zmq_out_port"], startup_reference=launch["command"][3])
