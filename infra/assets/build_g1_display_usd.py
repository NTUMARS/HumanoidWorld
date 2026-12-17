"""Build the registered G1 display asset (the finished robot appearance) and register it for the runtime release.

Explicit offline asset operation: the display layer that every render references, written with
repository-relative asset paths to ``robot:g1`` ``files.display_usd`` and recorded in
``configs/distribution/g1_runtime.json`` ``explicit_files``. Run it after any change to the display sources
(``rendering/g1_finish.py``, ``mjcf_visuals.py``, ``camera_mounts.py``, the MJCF visuals, materials or camera
mounts), then publish the release with ``infra/assets/publish_runtime_assets.py --publish``. Renders fall back to
the local display cache, with a notice, while the registered asset is stale.

    PYTHONPATH=src .venv_sim/bin/python infra/assets/build_g1_display_usd.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from humanoid_newton.rendering.robot_visual_cache import (  # noqa: E402
    ROBOT_ASSET, build_display_asset, display_asset_paths, display_path,
)
from humanoid_newton.runtime.project_catalog import asset_file  # noqa: E402

CONFIG = ROOT / 'configs/distribution/g1_runtime.json'


def register(path: Path, config: Path = CONFIG) -> dict:
    """Record the payload's size, hash and mode as an explicit runtime file of the G1 release."""
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    record = dict(size_bytes=path.stat().st_size, sha256=digest, mode=0o644)
    data = json.loads(config.read_text())
    data.setdefault('explicit_files', {})[path.relative_to(ROOT).as_posix()] = record
    data['explicit_files'] = dict(sorted(data['explicit_files'].items()))
    text = json.dumps(data, indent=2, ensure_ascii=False)
    # Keep the config's one-line string lists (registered_models, executables, exclude_patterns) one line.
    text = re.sub(r'\[\n\s+("[^"\n]*"(?:,\n\s+"[^"\n]*")*)\n\s+\]',
                  lambda m: '[' + re.sub(r',\n\s+', ', ', m[1]) + ']' if len(m[0]) < 400 else m[0], text)
    with tempfile.NamedTemporaryFile('w', dir=config.parent, prefix='.g1_runtime_', suffix='.tmp', delete=False) as out:
        out.write(text + '\n')
    os.chmod(out.name, config.stat().st_mode & 0o777)
    os.replace(out.name, config)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mjcf', type=Path, default=asset_file(ROBOT_ASSET, 'inspire_controller_mjcf'))
    parser.add_argument('--no-register', action='store_true', help='build only; leave the release config unchanged')
    args = parser.parse_args()
    output = display_path()
    summary = build_display_asset(args.mjcf, output)
    missing = [asset for asset in display_asset_paths(output)
               if not asset.endswith(('OmniPBR.mdl', 'OmniGlass.mdl')) and not (output.parent / asset).exists()]
    if missing:
        raise FileNotFoundError(f'Display asset paths do not resolve: {missing[:5]}')
    if not args.no_register:
        summary['release_record'] = register(output)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
