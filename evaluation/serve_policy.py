"""Policy server: runs in the policy's own interpreter (`<python> -I -B`), loads
`evaluation/policy/<name>/model.py`, and answers the simulation's requests on a Unix socket until it closes.

A model whose get_action also returns `poly_coeff` and `polynomial` (FLASH with execution control_rate) has them
passed on (reply meta `polynomial`, array `poly_coeff`) for the runner's control-rate execution
(evaluation/control_rate.py); every other reply is unchanged.

Started by the simulation side (evaluation/policy_client.PolicyClient), never by hand. Wire: JSON header and raw numpy
arrays (evaluation/policy_wire.py, standard library and numpy only). The model contract is in
evaluation/README.md#the-model-interface.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
HORIZON = 40  # chunk rows the runner holds; shorter chunks are padded with their last row
WIDTH = {'sonic_dfx6': 76, 'sonic_hand7': 78, 'joint47': 47, 'a26_g1_hybrid78_v1': 78}


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def observation(meta, arrays):
    """The model's observation from one request (evaluation/README.md#observations)."""
    obs = dict(frame=int(meta['frame']), history_frame=int(meta['history_frame']), seed=int(meta['seed']),
               state=arrays['state'],
               past_actions=arrays['past_actions'], history_valid=arrays['history_valid'],
               images={c: arrays[f'current_{c}'] for c in ('ego_view', 'chest')},
               history_images={c: arrays[f'history_{c}'] for c in ('ego_view', 'chest')})
    if 'video_ego_view' in arrays:
        obs['video'] = {c: arrays[f'video_{c}'] for c in ('ego_view', 'chest')}
    return obs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config-json', type=Path, required=True, help='deploy.yml resolved by the simulation side')
    p.add_argument('--policy', required=True)
    p.add_argument('--socket', type=Path, required=True)
    p.add_argument('--authkey-file', type=Path, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--report', type=Path, required=True, help='JSON written once the model is loaded')
    p.add_argument('--persistent', action='store_true',
                   help='keep serving after a client closes and accept several clients (each in its own thread; one '
                        'get_action at a time): one loaded model shared by consecutive or parallel evaluation runs, '
                        'which connect through HB_POLICY_SERVER_DIR (policy_client.PolicyClient). Stop it with SIGTERM.')
    args = p.parse_args()
    started = time.monotonic()
    wire = load_by_path('policy_wire', REPO/'evaluation/policy_wire.py')
    cfg = json.loads(args.config_json.read_text())
    cfg.update(task=args.task, device=args.device, work_dir=str(args.socket.parent))
    import numpy as np
    model = load_by_path(f'policy_{cfg["policy_name"]}', Path(cfg['folder'])/'model.py').Model(cfg)
    width = WIDTH[cfg['action_space']]
    result = dict(policy=args.policy, checkpoint=cfg['checkpoint_path'], checkpoint_name=cfg['checkpoint_name'],
                  task_text=args.task, action_space=cfg['action_space'],
                  history_length=getattr(model, 'history_length', 1),
                  video_frames=getattr(model, 'video_frames', 0), status='loaded',
                  load_seconds=round(time.monotonic()-started, 1))
    result.update(getattr(model, 'info', {}))  # the model's own fields win (e.g. GR00T's formalized task text)
    result.update(task_arg=args.task, persistent=args.persistent, wire_array_aliases=True)
    import threading
    from multiprocessing.connection import Listener
    listener = Listener(str(args.socket), family='AF_UNIX', authkey=bytes.fromhex(args.authkey_file.read_text().strip()))
    args.report.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(dict(event='ready', socket=str(args.socket), load_seconds=result['load_seconds'])), flush=True)
    lock = threading.Lock()  # one get_action at a time: each request seeds its own sampling (obs['seed'])

    def serve(connection):
        # One client connection is one rollout (eval_queue workers reconnect per rollout): a stateful model clears
        # its episode state in reset(). With several workers on one server their rollouts interleave, so keep
        # per-episode state out of the model or evaluate it with --workers 1.
        if hasattr(model, 'reset'):
            with lock:
                model.reset()
        while True:
            try:
                meta, arrays = wire.unpack(connection.recv_bytes())
            except EOFError:
                break
            if meta.get('kind') == 'close':
                connection.send_bytes(wire.pack(dict(kind='closed')))
                break
            try:
                with lock:
                    t0 = time.monotonic()  # head_s: the model's own time, not the wait for another client's request
                    out = model.get_action(observation(meta, arrays))
                out = out if isinstance(out, dict) else dict(action=out)
                action = np.asarray(out['action'], np.float32)
                rows = len(action)
                if action.ndim != 2 or action.shape[1] != width or not 1 <= rows <= HORIZON:
                    raise ValueError(f'get_action returned {action.shape}; expected (1..{HORIZON}, {width})')
                if not np.isfinite(action).all():
                    raise ValueError('get_action returned non-finite values')
                execution_steps = out.get('execution_steps', rows)
                if (isinstance(execution_steps, (bool, np.bool_))
                        or not isinstance(execution_steps, (int, np.integer)) or not 1 <= execution_steps <= rows):
                    raise ValueError(f'execution_steps must be in 1..{rows}, got {execution_steps!r}')
                action = np.vstack([action, np.repeat(action[-1:], HORIZON-rows, axis=0)])
                seconds = round(time.monotonic()-t0, 4)
                reply = dict(kind='action', frame=int(meta['frame']), execution_steps=int(execution_steps), action_rows=rows,
                             sampling_steps=int(out.get('sampling_steps', 0)),
                             history_rows=int((arrays['history_valid'] > .5).sum()), encode_s=0., head_s=seconds)
                router = np.asarray(out.get('router', np.zeros(width)), np.float32)
                arrays_out = dict(action=action, router=router)
                if out.get('poly_coeff') is not None:  # control-rate execution (evaluation/control_rate.py, FLASH)
                    coeff = np.asarray(out['poly_coeff'], np.float64)
                    if coeff.ndim != 2 or coeff.shape[1] != width or not np.isfinite(coeff).all():
                        raise ValueError(f'get_action returned poly_coeff {coeff.shape}; expected (C, {width})')
                    reply['polynomial'] = dict(out['polynomial'])
                    arrays_out['poly_coeff'] = coeff
                connection.send_bytes(wire.pack(reply, arrays_out))
            except Exception as error:  # report to the client, keep the model loaded
                import traceback
                kind = 'oom' if type(error).__name__ == 'OutOfMemoryError' else 'error'
                if kind == 'oom' and 'torch' in sys.modules:  # the GPU is shared: free the cache, let the client retry
                    sys.modules['torch'].cuda.empty_cache()
                connection.send_bytes(wire.pack(dict(kind=kind, error=f'{type(error).__name__}: {error}',
                                                     traceback=traceback.format_exc())))

    if not args.persistent:
        with listener.accept() as connection:
            serve(connection)
        listener.close()
        return

    def serve_and_close(connection):
        try:
            serve(connection)
        except (EOFError, OSError) as error:  # a client that died mid-request ends only its own connection
            print(json.dumps(dict(event='client_lost', error=str(error))), flush=True)
        finally:
            connection.close()

    while True:  # until SIGTERM
        try:
            connection = listener.accept()
        except Exception as error:  # e.g. a failed authentication: keep serving the others
            print(json.dumps(dict(event='accept_failed', error=f'{type(error).__name__}: {error}')), flush=True)
            continue
        threading.Thread(target=serve_and_close, args=(connection,), daemon=True).start()


if __name__ == '__main__':
    main()
