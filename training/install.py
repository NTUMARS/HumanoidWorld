#!/usr/bin/env python3
"""Install what one large model needs: the pinned upstream checkout, its Python environment and its base weights.

    python training/install.py gr00t                 # or psi_zero, fastwam; several at once are fine
    python training/install.py fastwam --skip weights

Needs `git` and `uv`, Linux x86-64 and an NVIDIA driver for CUDA 12.8 (Psi-Zero: the CUDA version of its lock file).
Versions and revisions are in training/upstream.lock.json. Gated third-party base weights (NVIDIA Cosmos for GR00T)
need a Hugging Face token with access to them in HF_TOKEN. Each step is skipped when it is already done, so the
command can be repeated.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training import paths  # noqa: E402

STEPS = ('source', 'environment', 'weights')
CU128 = 'https://download.pytorch.org/whl/cu128'
FLASH_ATTENTION = 'https://github.com/Dao-AILab/flash-attention/releases/download/v{version}/{wheel}'


def run(command, **kwargs):
    print('+', shlex.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def install_source(model):
    lock, folder = paths.LOCK[model], paths.upstream(model)
    environment = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1')
    if not (folder / '.git').exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        run(['git', 'clone', '--no-checkout', lock['repository'], folder], env=environment)
        run(['git', '-C', folder, 'checkout', '--detach', lock['commit']], env=environment)
    head = subprocess.run(['git', '-C', str(folder), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                          text=True).stdout.strip()
    if head != lock['commit']:
        raise SystemExit(f'{folder} is at {head}, expected {lock["commit"]}')
    print(f'{folder}: {head}')


def flash_attention(python, pip, version, torch_version, tag):
    new_abi = subprocess.run([str(python), '-c', 'import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI)'], check=True,
                             capture_output=True, text=True).stdout.strip() == 'True'
    wheel = (f'flash_attn-{version}+cu12torch{torch_version}cxx11abi{"TRUE" if new_abi else "FALSE"}-{tag}-{tag}-'
             'linux_x86_64.whl')
    run([*pip, '--no-deps', FLASH_ATTENTION.format(version=version, wheel=wheel)])


def install_environment(model):
    python, source = paths.python(model), paths.upstream(model)
    if not python.exists():
        run(['uv', 'venv', '--python', paths.LOCK[model]['python'], python.parents[1]])
    pip = ['uv', 'pip', 'install', '--python', python]
    environment = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1')
    if model == 'gr00t':
        run([*pip, '--index-strategy', 'unsafe-best-match', '-r', paths.ROOT / 'training/envs/gr00t.txt'])
        flash_attention(python, pip, '2.8.3', '2.9', 'cp312')
    elif model == 'psi_zero':
        exported = python.parents[1] / 'requirements.txt'
        run(['uv', 'export', '--project', source, '--frozen', '--no-hashes', '--no-emit-project',
             '--no-default-groups', '--group', 'psi', '--group', 'serve', '--format', 'requirements-txt', '-o',
             exported], env=environment)
        lines = exported.read_text().splitlines()  # evdev (keyboard teleoperation) needs kernel headers; unused here
        exported.write_text('\n'.join(x for x in lines if not re.match(r'evdev\b', x)) + '\n')
        run([*pip, '-r', exported], env=environment)
        flash_attention(python, pip, '2.7.4.post1', '2.7', 'cp311')
        run([*pip, 'python-dotenv', 'pyarrow'])
        # scripts/train.py refuses to start without a .env file; it holds no secrets here
        (source / '.env').write_text(''.join(f'{k}={v}\n' for k, v in dict(
            PSI_HOME=paths.weights(model), DATA_HOME=paths.CACHE, HF_HOME=paths.CACHE / 'huggingface',
            TORCH_HOME=paths.CACHE / 'torch', HF_LEROBOT_HOME=paths.CACHE / 'views', OMP_NUM_THREADS=4,
            TOKENIZERS_PARALLELISM='false', PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',
            NO_ALBUMENTATIONS_UPDATE=1, WANDB_MODE='disabled').items()))
    else:
        pins = tomllib.loads((source / 'pyproject.toml').read_text())['project']['dependencies']
        run([*pip, '--index-strategy', 'unsafe-best-match', '--extra-index-url', CU128, *pins])
    run([*pip, '--no-deps', '-e', source], env=environment)
    run([python, '-c', {'gr00t': 'import torch, flash_attn, gr00t', 'psi_zero': 'import torch, flash_attn, psi',
                        'fastwam': 'import torch, deepspeed, fastwam'}[model] + '; print("torch", torch.__version__)'])


def install_weights(model):
    """Downloaded with the huggingface_hub of the model's own environment."""
    for item in paths.LOCK[model]['weights']:
        target = dict(cache_dir=str(paths.HUB)) if item.get('hub_cache') else \
            dict(local_dir=str(paths.weights(model) / item['folder']))
        call = dict(repo_id=item['repo'], revision=item['revision'], allow_patterns=item.get('files'), **target)
        if 'note' in item:
            print(f'{item["repo"]}: {item["note"]}')
        run([paths.python(model), '-c', 'import json, sys; from huggingface_hub import snapshot_download; '
             'print(snapshot_download(**json.loads(sys.argv[1])))', json.dumps(call)])
        if item.get('hub_cache'):  # upstream asks for the branch `main`; offline it must resolve to the pinned revision
            ref = paths.HUB / ('models--' + item['repo'].replace('/', '--')) / 'refs/main'
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(item['revision'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('models', nargs='+', choices=sorted(paths.LOCK), metavar='MODEL',
                        help=', '.join(sorted(paths.LOCK)))
    parser.add_argument('--skip', action='append', default=[], choices=STEPS, help='leave out a step; repeatable')
    args = parser.parse_args()
    for tool in ('git', 'uv'):
        if shutil.which(tool) is None:
            raise SystemExit(f'{tool} is not installed')
    for model in args.models:
        if 'source' not in args.skip:
            install_source(model)
        if 'environment' not in args.skip:
            install_environment(model)
        if 'weights' not in args.skip:
            install_weights(model)
        if not args.skip:
            paths.installed(model).write_text(json.dumps(paths.LOCK[model], indent=2) + '\n')
            print(f'{model}: ready')


if __name__ == '__main__':
    main()
