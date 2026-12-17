"""Generalization protocol v2, shared by every task's generalization suite.

Counts per model and checkpoint:
  normal evaluation (unperturbed)   50 episodes (unchanged)
  (a) visual appearance            100 trials
  (b) spatial layout                50 trials
  (c) object geometry               50 trials
  (d) robot state                   50 trials
  (e) cross scene                   50 trials   -> 300 generalization trials

Base layouts. Base b is the normal evaluation's held-out random layout b (in the H2 runners layout seed 1000 + b,
policy seed 200000 + b). (a), (c), (d) and (e) cover bases 0-49 of the normal batch ((a) twice), so every trial pairs
with the unperturbed result of the same model on the same layout and seed, and each class's paired baseline is the
normal 50-episode rate. (b) is placement within the training ranges: 50 fresh
held-out layouts of the protocol's random profile, bases 50-99, run unperturbed; they are not in the normal batch, so
(b) is compared with the normal rate, not paired. Each task must keep bases 50-99 outside its training seeds.

Subclasses inside a class:
  (a) trial i: base i % 50, subclass i % len(subclasses). With 7 subclasses that is 15/15/14/14/14/14/14, and the
      two trials on one base fall in different subclasses (50 % 7 != 0). The magnitudes stay the v1 values.
  (c), (e) variant k of n on the bases with base % n == k (two variants: 25 even + 25 odd bases).
  (d) trial j on base j with its own draw seed.

The H2 pour and bottle runners also support a v1 subset with 56 trials via --suite v1
(21 visual, 10 out-of-range placements, 10 geometry, 10 arm postures and 5 in the EAI room).
Report this subset separately from earlier runs with other scenes and from v2.
"""
from __future__ import annotations

import math

VERSIONS = ('v1', 'v2')
DEFAULT_VERSION = 'v2'
ENV = 'HB_GEN_SUITE'  # inherited by spawned renderer children, so they build the same trial list
NORMAL_EPISODES = 50
COUNTS = dict(a=100, b=50, c=50, d=50, e=50)
TOTAL = sum(COUNTS.values())
IN_RANGE_FIRST_BASE = NORMAL_EPISODES  # (b): bases 50-99
CLASSES = ('a', 'b', 'c', 'd', 'e')


def version_from_env() -> str:
    import os
    version = os.environ.get(ENV, DEFAULT_VERSION)
    if version not in VERSIONS:
        raise SystemExit(f'{ENV}={version!r}: expected one of {VERSIONS}')
    return version


def set_env(version: str) -> None:
    import os
    if version not in VERSIONS:
        raise SystemExit(f'--suite {version!r}: expected one of {VERSIONS}')
    os.environ[ENV] = version


def visual(subclasses, n: int | None = None) -> list[dict]:
    n = COUNTS['a'] if n is None else n
    return [dict(cls='a', sub=subclasses[i % len(subclasses)], base=i % NORMAL_EPISODES) for i in range(n)]


def in_range(sub: str = 'in_range', n: int | None = None) -> list[dict]:
    n = COUNTS['b'] if n is None else n
    return [dict(cls='b', sub=sub, base=IN_RANGE_FIRST_BASE + j) for j in range(n)]


def alternating(cls: str, variants, n: int | None = None) -> list[dict]:
    """variants: [(subclass, extra fields)]; variant k on the bases with base % len(variants) == k, grouped by variant."""
    n = COUNTS[cls] if n is None else n
    out = []
    for k, (sub, extra) in enumerate(variants):
        out += [dict(cls=cls, sub=sub, base=b, **extra) for b in range(n) if b % len(variants) == k]
    return out


def per_base(cls: str, sub: str, extra, n: int | None = None) -> list[dict]:
    """Trial j on base j; extra(j) -> its own fields (e.g. a draw seed)."""
    n = COUNTS[cls] if n is None else n
    return [dict(cls=cls, sub=sub, base=j, **extra(j)) for j in range(n)]


def check(trials: list[dict]) -> list[dict]:
    """The v2 counts, and no (class, subclass, base) twice."""
    counts = {c: sum(t['cls'] == c for t in trials) for c in CLASSES}
    if counts != COUNTS:
        raise AssertionError(f'generalization v2 counts {counts}, expected {COUNTS}')
    keys = [(t['cls'], t['sub'], t['base']) for t in trials]
    if len(set(keys)) != len(keys):
        raise AssertionError('a (class, subclass, base) appears twice')
    return trials


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval of k successes in n."""
    if not n:
        return 0., 1.
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0., centre - half), min(1., centre + half)


def mcnemar_p(gained: int, lost: int) -> float:
    """Exact two-sided McNemar p of paired outcomes: gained = ok perturbed / fail unperturbed, lost = the reverse."""
    n = gained + lost
    if not n:
        return 1.
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return min(1., 2 * tail)


def rate_ci(k: int, n: int) -> str:
    if not n:
        return 'n/a'
    lo, hi = wilson(k, n)
    return f'{100 * k / n:.0f}% ({k}/{n}; 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)'


if __name__ == '__main__':
    demo = (visual(('lighting', 'distractors', 'texture', 'color', 'overexposure', 'noise_blur', 'camera_pose'))
            + in_range() + alternating('c', [('larger', {}), ('smaller', {})])
            + per_base('d', 'arm_posture', lambda j: {}) + alternating('e', [('scene0', {}), ('scene1', {})]))
    check(demo)
    from collections import Counter
    print(TOTAL, Counter((t['cls'], t['sub']) for t in demo))
