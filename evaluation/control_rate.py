"""Control-rate execution of a polynomial action chunk (FLASH).

FLASH (evaluation/baselines/flash.py) predicts its chunk as a polynomial in time. Its upstream runner
(NTUMARS/FLASH-Policy @ f47e490, roboverse_learn/il/runners/default_eval_runner.py `_resample_polynomial`) evaluates
that polynomial at the simulator's control rate and sends the analytic derivative as the velocity feed-forward. Here
the adapter returns the polynomial beside the 30 Hz rows (reply meta `polynomial`, array `poly_coeff`) and the runner
evaluates it at every step of the downstream controller instead of holding or interpolating the 30 Hz rows:

- H2 (evaluation/runners/h2_sharpa_policy_eval.py): at each 500 Hz physics step, the 31 body PD targets and the 44 Sharpa
  targets; once an arm has the feed-forward (ENGAGE), its dq target is the polynomial's time derivative;
- G1 (the evaluation/runners/<task>_policy_eval.py runners): at each 20 ms control period, the SONIC token and the INSPIRE
  DFX6 commands.

Query times, rendered observations and the number of executed rows (H2 16, G1 12) are unchanged, and the rows
recorded as executed (the next query's history) are still the 30 Hz rows, i.e. the polynomial at the frame times, as
in training. A reply without a polynomial (every other model, or a FLASH entry with `execution: frame_rate`) runs the
original per-frame path. Standard library and numpy only: the simulation side and the policy servers both load it.
"""
from __future__ import annotations

import numpy as np

EXECUTIONS = ('frame_rate', 'control_rate')


def legendre(s: float, degree: int):
    """Shifted Legendre P_n(s), n = 0..degree, on s in [0, 1] and dP_n/ds (the recurrence of flash.legendre_basis),
    float64 vectors of degree + 1 values."""
    x = 2.0 * float(s) - 1.0
    P = np.zeros(degree + 1)
    dP = np.zeros(degree + 1)
    P[0] = 1.0
    if degree >= 1:
        P[1], dP[1] = x, 1.0
    for n in range(1, degree):
        P[n + 1] = ((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1)
        dP[n + 1] = ((2 * n + 1) * (P[n] + x * dP[n]) - n * dP[n - 1]) / (n + 1)
    return P, 2.0 * dP


class PolynomialChunk:
    """One query's polynomial in physical units: the action at grid position s is sum_c P_c(s) coeff[c]; time t (s)
    after the query frame is s = s0 + t * frame_hz * ds_per_frame (row k of the 30 Hz chunk: t = k / frame_hz)."""

    def __init__(self, coeff, *, s0, ds_per_frame, frame_hz, rows, degree, basis='legendre'):
        if basis != 'legendre':
            raise ValueError(f'polynomial basis {basis!r}: only legendre')
        self.coeff = np.asarray(coeff, np.float64)
        if self.coeff.ndim != 2 or self.coeff.shape[0] != int(degree) + 1 or not np.isfinite(self.coeff).all():
            raise ValueError(f'poly_coeff {self.coeff.shape}: expected ({int(degree) + 1}, action_dim) finite values')
        self.degree, self.s0, self.frame_hz, self.rows = int(degree), float(s0), float(frame_hz), int(rows)
        self.ds_dt = float(ds_per_frame) * self.frame_hz  # grid units per second
        self.t_end = self.rows / self.frame_hz  # the chunk's span; beyond it the value holds (never reached)
        self.evaluations = 0

    @classmethod
    def from_reply(cls, meta: dict, arrays: dict):
        """The polynomial of a policy reply (serve_policy.py / h2_sharpa_policy_server.py), or None."""
        spec = (meta or {}).get('polynomial')
        if not spec or 'poly_coeff' not in (arrays or {}):
            return None
        return cls(arrays['poly_coeff'], **{k: spec[k] for k in ('s0', 'ds_per_frame', 'frame_hz', 'rows', 'degree',
                                                                   'basis')})

    def check_rate(self, frame_hz: float):
        if abs(self.frame_hz - float(frame_hz)) > 1e-6:
            raise ValueError(f'the polynomial counts frames at {self.frame_hz} Hz, this runner at {frame_hz} Hz')
        return self

    def at(self, t: float):
        """(value (D,), velocity (D,) per second) at t seconds after the query frame (clipped to [0, t_end])."""
        t = min(max(float(t), 0.0), self.t_end)
        P, dP = legendre(self.s0 + t * self.ds_dt, self.degree)
        self.evaluations += 1
        return P @ self.coeff, (dP @ self.coeff) * self.ds_dt

    def frame_rows(self, n: int | None = None) -> np.ndarray:
        """(n, D) the polynomial at the frame times k / frame_hz, k = 0..n-1 (the 30 Hz rows)."""
        return np.stack([self.at(k / self.frame_hz)[0] for k in range(self.rows if n is None else n)])

    def describe(self) -> dict:
        return dict(basis='legendre', degree=self.degree, s0=self.s0, ds_dt_per_s=self.ds_dt, frame_hz=self.frame_hz,
                    rows=self.rows, span_s=round(self.t_end, 6))


class Execution:
    """A G1 runner's execution bookkeeping. `record` is a live dict for the run's report (policy_result.json
    `execution`): mode control_rate (every query carried a polynomial), frame_rate (none did) or mixed, and counts."""

    def __init__(self, frame_hz: float):
        self.frame_hz = float(frame_hz)
        self.record = dict(mode=None, queries=0, control_rate_queries=0, control_periods=0, polynomial_periods=0,
                           polynomial=None, max_frame_row_error=0.)

    def query(self, meta: dict, arrays: dict):
        """The reply's PolynomialChunk (checked against the runner's frame rate and its 30 Hz rows), or None."""
        r = self.record
        poly = PolynomialChunk.from_reply(meta, arrays)
        r['queries'] += 1
        if poly is not None:
            poly.check_rate(self.frame_hz)
            r['control_rate_queries'] += 1
            r['polynomial'] = r['polynomial'] or poly.describe()
            rows = np.asarray(arrays['action'], np.float64)[:poly.rows]
            r['max_frame_row_error'] = max(r['max_frame_row_error'], float(np.abs(poly.frame_rows(len(rows)) - rows).max()))
        r['mode'] = ('frame_rate' if r['control_rate_queries'] == 0 else
                     'control_rate' if r['control_rate_queries'] == r['queries'] else 'mixed')
        return poly

    def period(self, poly, t):
        """One control period: the polynomial's value at t seconds after its query frame (None without one)."""
        self.record['control_periods'] += 1
        if poly is None:
            return None
        self.record['polynomial_periods'] += 1
        return poly.at(t)[0]
