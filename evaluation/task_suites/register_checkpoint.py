"""Register a pinned A3/A7 checkpoint in the project's existing policy registry."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = {'act': 'ACT', 'fm-dit': 'FMDiT', 'groot': 'GR00T_N17',
            'psi0': 'PSI0', 'flash': 'FLASH', 'ode': 'ODEMLP'}


def verify_files(checkpoint, record):
    for entry in record['files']:
        path = checkpoint / Path(entry['path']).relative_to(record['prefix'])
        size = path.stat().st_size
        h = hashlib.sha256() if entry['sha256'] else hashlib.sha1(f'blob {size}\0'.encode())
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                h.update(block)
        if size != entry['size'] or h.hexdigest() != (entry['sha256'] or entry['oid']):
            raise ValueError(f'Checkpoint file differs from pinned revision: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=str.lower, choices=('a3', 'a7'), required=True)
    parser.add_argument('--family', choices=ADAPTERS, required=True)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, help='Policy upstream source directory')
    parser.add_argument('--hf-hub-cache', type=Path, help='Cosmos model cache for GR00T')
    parser.add_argument('--config', type=Path, help='JSON model configuration for the standard adapter')
    args = parser.parse_args()
    lock = Path(__file__).with_name('checkpoints_20261128.json')
    record, = [r for r in json.loads(lock.read_text(encoding='utf-8'))
               if r['task'] == args.task and r['repo'].endswith('/' + args.family)]
    checkpoint = args.model_root.resolve() / args.family / record['revision'] / record['prefix']
    python = args.python.absolute()
    if not python.is_file():
        parser.error(f'Missing model Python: {python}')
    if args.family == 'groot' and (not args.runtime or not args.hf_hub_cache):
        parser.error('GR00T needs --runtime and --hf-hub-cache')
    receipt = checkpoint / 'nas_download_receipt.json'
    verified = json.loads(receipt.read_text(encoding='utf-8')) if receipt.is_file() else {}
    if any(verified.get(k) != v for k, v in record.items()):
        verify_files(checkpoint, record)
        receipt.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    adapter = ADAPTERS[args.family]
    tag = args.task + '_v4_trim3f_final'
    path = ROOT / 'evaluation/policy' / adapter / 'deploy.yml'
    registry = yaml.safe_load(path.read_text(encoding='utf-8'))
    row = {'path': str(checkpoint), 'python': str(python)}
    if args.runtime:
        row['runtime'] = str(args.runtime.resolve(strict=True))
    config = json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
    if args.family == 'groot':
        from .run_suite import TASK_TEXT

        row['instruction'] = TASK_TEXT[args.task.upper()]
        config.update(hf_hub_cache=str(args.hf_hub_cache.resolve(strict=True)),
                      cosmos_revision='9ce19a195e423419c349abfc86fd07178b230561',
                      fp32_patch_embed=True)
        row['variant'] = 'hb'
    if config:
        row['config'] = config
    if registry['checkpoints'].get(tag) != row:
        registry['checkpoints'][tag] = row
        pending = path.with_suffix('.yml.pending')
        pending.write_text(yaml.safe_dump(registry, sort_keys=False), encoding='utf-8')
        pending.replace(path)
    print(f'{adapter}/{tag}')


if __name__ == '__main__':
    main()
