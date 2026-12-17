"""Policy server for the H2 + Sharpa pour-water policies (h2_sharpa_policy_eval.py); runs in the policy's own
interpreter (``<policy venv>/bin/python -I``), loads the model once and answers requests on a Unix socket until the
client closes it. ImageWAM: the reconstructed adapter (``--support``/h2_policy.py); pi0.5, GR00T N1.7, Psi0: an
adapter file (``--adapter``, h2_policy_adapters/<model>.py, class Policy(config, device) with ``info`` and ``act``).
Wire: evaluation/policy_wire.py (JSON header + raw numpy).

Request meta {seed}; arrays head, chest [, wrist] (480x640x3 uint8), state (78,), past_actions (16, 75),
history_valid (16,).
Reply arrays action (16, 75) physical (body_target31 DDS order + hands44 dataset order), raw (16, 75) normalized;
an adapter whose act returns a third element {polynomial, poly_coeff} (FLASH, execution control_rate) adds meta
`polynomial` and array `poly_coeff` (evaluation/control_rate.py).
"""
import argparse
import importlib.util
import json
from multiprocessing.connection import Listener
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
CAMERAS = ('head', 'chest', 'wrist')


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adapter', type=Path, help='other models: an adapter file with class Policy(config, device)')
    p.add_argument('--adapter-config', default='{}', help='JSON passed to the adapter Policy')
    p.add_argument('--support', type=Path, help='ImageWAM: directory with h2_policy.py, the model code, stats, text cache')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--weights', type=Path, help='FLUX.2 base and converted AE directory')
    p.add_argument('--stats', type=Path)
    p.add_argument('--text-cache', type=Path)
    p.add_argument('--socket', type=Path, required=True)
    p.add_argument('--authkey-file', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    started = time.monotonic()
    wire = load_by_path('policy_wire', REPO / 'evaluation/policy_wire.py')
    import numpy as np
    if args.adapter is not None:
        policy = load_by_path('h2_policy_adapter', args.adapter).Policy(json.loads(args.adapter_config), args.device)
    else:
        sys.path.insert(0, str(args.support))
        from h2_policy import H2Policy
        policy = H2Policy(args.checkpoint, args.weights, args.stats, args.text_cache, device=args.device)
    report = dict(policy.info, status='loaded', load_s=round(time.monotonic() - started, 1))
    args.report.write_text(json.dumps(report, indent=2))
    with Listener(str(args.socket), family='AF_UNIX', authkey=args.authkey_file.read_bytes()) as listener:
        with listener.accept() as connection:
            while True:
                try:
                    data = connection.recv_bytes()
                except EOFError:
                    break
                meta, arrays = wire.unpack(data)
                if meta.get('close'):
                    break
                t0 = time.perf_counter()
                try:
                    out = policy.act({k: arrays[k] for k in CAMERAS if k in arrays}, arrays['state'],
                                     arrays['past_actions'], arrays['history_valid'], seed=int(meta['seed']))
                    action, raw = out[0], out[1]
                    reply, reply_arrays = dict(ok=True, infer_s=time.perf_counter() - t0), dict(
                        action=action.astype(np.float32), raw=raw.astype(np.float32))
                    if len(out) > 2 and out[2] and out[2].get('poly_coeff') is not None:  # control-rate execution
                        reply['polynomial'] = dict(out[2]['polynomial'])
                        reply_arrays['poly_coeff'] = np.asarray(out[2]['poly_coeff'], np.float64)
                    connection.send_bytes(wire.pack(reply, reply_arrays))
                except Exception as error:  # noqa: BLE001 - reported to the client, which stops the episode
                    import traceback
                    connection.send_bytes(wire.pack(dict(ok=False, error=f'{type(error).__name__}: {error}',
                                                         traceback=traceback.format_exc())))


if __name__ == '__main__':
    main()
