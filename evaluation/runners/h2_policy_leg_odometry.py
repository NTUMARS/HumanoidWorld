"""Leg odometry for the walking-task policy evaluation (in the bulb-handover evaluation the robot must
be able to walk, not fall at once).

The evaluated policies output joint targets only (body_target31 + hands44); the a14 expert walked with SONIC and its
planner, whose base motion the targets do not state. This model reads the base motion the policy's own leg targets
imply: an MLP from the last WINDOW executed body targets (legs + waist, 15 joints, 30 Hz) to the base velocity in the
pelvis yaw frame (vx, vy, yaw rate), trained on the a14 expert data (observation.base_velocity, measured). The
evaluation moves the torso-support anchor with this velocity (h2_sharpa_policy_eval.py --assist anchor), so a policy
that produces the expert's gait travels like the expert; one that stands still stays put.

    .venv_sim/bin/python evaluation/runners/h2_policy_leg_odometry.py train --out data/hb_models/a14_support/leg_odometry.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/h2_screw_bulb_handover_new/h2_screw_bulb_handover_r2/lerobot'
WINDOW, JOINTS, HZ = 24, slice(0, 15), 30.


def features(window: np.ndarray) -> np.ndarray:
    """(N, WINDOW, 15) targets, oldest first -> (N, F): the current posture, the window relative to it, and its
    frame-to-frame differences."""
    current = window[:, -1]
    relative = window - current[:, None]
    delta = np.diff(window, axis=1) * HZ
    return np.concatenate([current, relative.reshape(len(window), -1), delta.reshape(len(window), -1)], 1).astype(np.float32)


def features_torch(window):
    """features() on a torch (N, WINDOW, 15) batch."""
    import torch
    current = window[:, -1]
    relative = window - current[:, None]
    delta = (window[:, 1:] - window[:, :-1]) * HZ
    return torch.cat([current, relative.flatten(1), delta.flatten(1)], 1)


def augment(window, generator):
    """Policy-like execution noise on expert target windows (GR00T's executed leg targets jump by a
    median 0.03-0.05 rad, p90 0.19-0.27 rad, where one 16-row chunk ends and the next begins, and jitter ~3x the
    expert's standing rows inside a chunk): per-row noise plus a piecewise-constant offset that changes every 16 rows
    at a random phase. The velocity label stays the expert's, so the model learns that such jumps are not motion."""
    import torch
    n, w, j = window.shape
    row_sigma = torch.rand(n, 1, 1, generator=generator) * .012
    out = window + torch.randn(n, w, j, generator=generator) * row_sigma
    phase = torch.randint(0, 16, (n,), generator=generator)
    segment = (torch.arange(w)[None] + phase[:, None]) // 16                       # 0, 1 (or 2) per row
    jump_sigma = torch.rand(n, 1, 1, generator=generator) * .08
    offsets = torch.randn(n, 3, j, generator=generator) * jump_sigma               # one offset per segment
    out = out + torch.gather(offsets, 1, segment[:, :, None].expand(n, w, j))
    keep = (torch.rand(n, 1, 1, generator=generator) < .25).float()                 # a quarter stay clean
    return keep * window + (1 - keep) * out


def episode_arrays(e: int):
    import pyarrow.parquet as pq
    t = pq.read_table(DATA / f'data/chunk-000/episode_{e:06d}.parquet',
                      columns=['action.body_target', 'observation.base_velocity']).to_pydict()
    return (np.asarray(t['action.body_target'], np.float32)[:, JOINTS],
            np.asarray(t['observation.base_velocity'], np.float32))


def windows(targets: np.ndarray) -> np.ndarray:
    padded = np.concatenate([np.repeat(targets[:1], WINDOW - 1, 0), targets], 0)
    index = np.arange(len(targets))[:, None] + np.arange(WINDOW)[None]
    return padded[index]


class Odometry:
    """The trained model at inference: velocity of the newest row of a target history (oldest first)."""

    def __init__(self, path: Path):
        import torch
        blob = torch.load(path, map_location='cpu', weights_only=False)
        self.torch = torch
        self.net = build(blob['inputs'], blob['hidden'])
        self.net.load_state_dict(blob['state'])
        self.net.eval()
        self.mean, self.std = blob['mean'], blob['std']
        self.info = {k: blob[k] for k in ('window', 'validation', 'trained_on')}

    def velocity(self, history: np.ndarray) -> np.ndarray:
        rows = np.asarray(history, np.float32)[:, JOINTS]
        if len(rows) < WINDOW:
            rows = np.concatenate([np.repeat(rows[:1], WINDOW - len(rows), 0), rows], 0)
        x = (features(rows[None, -WINDOW:]) - self.mean) / self.std
        with self.torch.no_grad():
            return self.net(self.torch.from_numpy(x)).numpy()[0].astype(float)


def build(inputs: int, hidden: int):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))


def integrate(velocity: np.ndarray, yaw0: float = 0.) -> np.ndarray:
    """Planar path (x, y, yaw) from pelvis-frame velocities at HZ."""
    out, x, y, yaw = [], 0., 0., yaw0
    for vx, vy, wz in velocity:
        x += (np.cos(yaw) * vx - np.sin(yaw) * vy) / HZ
        y += (np.sin(yaw) * vx + np.cos(yaw) * vy) / HZ
        yaw += wz / HZ
        out.append((x, y, yaw))
    return np.asarray(out)


def train(out: Path, epochs: int, hidden: int, seed: int, augmented: bool = False):
    import torch
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    episodes = sorted(int(p.stem.split('_')[1]) for p in (DATA / 'data/chunk-000').glob('episode_*.parquet'))
    rng = np.random.default_rng(seed)
    held = set(rng.choice(episodes, size=len(episodes) // 5, replace=False).tolist())
    data = {e: episode_arrays(e) for e in episodes}
    def stack(ids):
        x = np.concatenate([features(windows(data[e][0])) for e in ids])
        y = np.concatenate([data[e][1] for e in ids])
        return x, y
    train_ids, val_ids = [e for e in episodes if e not in held], sorted(held)
    wt = torch.from_numpy(np.concatenate([windows(data[e][0]) for e in train_ids]))
    xt, yt = stack(train_ids)
    xv, yv = stack(val_ids)
    mean, std = xt.mean(0), xt.std(0) + 1e-6
    net = build(xt.shape[1], hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt = torch.from_numpy((xt - mean) / std), torch.from_numpy(yt)
    Xv, Yv = torch.from_numpy((xv - mean) / std), torch.from_numpy(yv)
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(Xt))
        mean_t, std_t = torch.from_numpy(mean), torch.from_numpy(std)
        for k in range(0, len(Xt), 1024):
            idx = order[k:k + 1024]
            x = (features_torch(augment(wt[idx], generator)) - mean_t) / std_t if augmented else Xt[idx]
            loss = torch.nn.functional.smooth_l1_loss(net(x), Yt[idx], beta=.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if epoch % 10 == 9 or epoch == epochs - 1:
            net.eval()
            with torch.no_grad():
                pv = net(Xv).numpy()
            r2 = 1 - ((pv - yv) ** 2).sum(0) / ((yv - yv.mean(0)) ** 2).sum(0)
            print(f'epoch {epoch + 1}: val R2 vx {r2[0]:.3f} vy {r2[1]:.3f} wz {r2[2]:.3f}', flush=True)
    net.eval()
    # Path check on the held-out episodes: integrate the predicted and the measured velocities.
    paths = []
    with torch.no_grad():
        for e in val_ids:
            x = torch.from_numpy((features(windows(data[e][0])) - mean) / std)
            pred = net(x).numpy()
            a, b = integrate(pred), integrate(data[e][1])
            travelled = float(np.sum(np.linalg.norm(np.diff(b[:, :2], axis=0), axis=1)))
            paths.append(dict(episode=e, travelled_m=round(travelled, 2),
                              end_error_m=round(float(np.linalg.norm(a[-1, :2] - b[-1, :2])), 3),
                              max_error_m=round(float(np.linalg.norm(a[:, :2] - b[:, :2], axis=1).max()), 3),
                              end_yaw_error_deg=round(float(np.degrees(a[-1, 2] - b[-1, 2])), 1)))
    r2 = 1 - ((pv - yv) ** 2).sum(0) / ((yv - yv.mean(0)) ** 2).sum(0)
    validation = dict(r2=dict(vx=round(float(r2[0]), 3), vy=round(float(r2[1]), 3), wz=round(float(r2[2]), 3)),
                      held_out=val_ids, paths=paths,
                      median_end_error_m=round(float(np.median([p['end_error_m'] for p in paths])), 3),
                      median_max_error_m=round(float(np.median([p['max_error_m'] for p in paths])), 3),
                      median_abs_end_yaw_error_deg=round(float(np.median([abs(p['end_yaw_error_deg']) for p in paths])), 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), inputs=xt.shape[1], hidden=hidden, mean=mean, std=std, window=WINDOW,
                    validation=validation, trained_on=str(DATA), joints='body_target 0-14 (legs, waist)',
                    augmented=augmented), out)
    (out.with_suffix('.json')).write_text(json.dumps(validation, indent=1) + '\n')
    print(json.dumps({k: v for k, v in validation.items() if k != 'paths'}, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--epochs', type=int, default=60)
    t.add_argument('--hidden', type=int, default=256)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--augment', action='store_true', help='policy-like chunk jumps and row noise on the inputs')
    args = p.parse_args()
    if args.command == 'train':
        train(args.out, args.epochs, args.hidden, args.seed, args.augment)


if __name__ == '__main__':
    main()
