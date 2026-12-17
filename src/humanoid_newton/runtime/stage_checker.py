"""Per-environment ordered stage lifecycle driven by trusted predicate adapters.

This module does not derive grasp/contact facts. Callers must supply predicates
computed from a coherent physics snapshot, never from an agent's action response.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class StageRule:
    name: str
    predicates: tuple[str, ...]
    dwell_s: float
    timeout_s: float


class StageChecker:
    def __init__(self, rules, final_predicates, *, final_dwell_s=1., final_timeout_s=10., max_sample_gap_s=.1, execution_errors_separate=False):
        if not math.isfinite(max_sample_gap_s) or max_sample_gap_s <= 0:
            raise ValueError('Maximum sample gap must be finite and positive')
        self.execution_errors_separate = execution_errors_separate
        self.max_sample_gap_s = max_sample_gap_s
        self.rules = tuple(rules)
        self.final_predicates = tuple(final_predicates)
        if not self.rules or len({r.name for r in self.rules}) != len(self.rules):
            raise ValueError('Stages must be nonempty and uniquely named')
        for predicates, dwell, timeout in [
                *((r.predicates, r.dwell_s, r.timeout_s) for r in self.rules),
                (self.final_predicates, final_dwell_s, final_timeout_s)]:
            if not predicates or any(not isinstance(p, str) or not p for p in predicates):
                raise ValueError('Nonempty predicate names required')
            if not all(math.isfinite(v) for v in (dwell, timeout)) or not 0 <= dwell < timeout:
                raise ValueError('Require finite 0 <= dwell < timeout')
        self.final_dwell_s, self.final_timeout_s = final_dwell_s, final_timeout_s
        self.index = 0
        self.last_step = -1
        self.last_time = None
        self.entered_at = None
        self.holding_since = None
        self.status = 'running'
        self.failure_reason = None
        self.events = []

    def update(self, *, step, sim_time_s, facts, valid=True, failure=None):
        if self.status != 'running':
            raise RuntimeError('Episode is terminal; construct a new checker for reset')
        if (type(step) is not int or step <= self.last_step or not math.isfinite(sim_time_s)
                or sim_time_s < 0 or (self.last_time is not None and sim_time_s <= self.last_time)):
            raise ValueError('Snapshot step and simulation time must increase')
        if self.last_time is not None and sim_time_s-self.last_time > self.max_sample_gap_s + 1e-9:
            self.holding_since = None
        self.last_step, self.last_time = step, sim_time_s
        if self.entered_at is None:
            self.entered_at = sim_time_s
            self._event('entered', sim_time_s)
        final = self.index == len(self.rules)
        rule = None if final else self.rules[self.index]
        required = self.final_predicates if final else rule.predicates
        dwell = self.final_dwell_s if final else rule.dwell_s
        timeout = self.final_timeout_s if final else rule.timeout_s
        if not valid:
            failure = 'invalid_physics_snapshot'
        elif any(p not in facts or type(facts[p]) is not bool for p in required):
            failure = 'missing_or_invalid_predicate'
        if failure:
            is_error = failure in ('invalid_physics_snapshot', 'missing_or_invalid_predicate')
            self.status = 'error' if self.execution_errors_separate and is_error else 'failed'
            self.failure_reason = failure
            self._event('failed', sim_time_s)
        elif sim_time_s - self.entered_at >= timeout:
            self.status, self.failure_reason = 'failed', 'final_timeout' if final else 'stage_timeout'
            self._event('failed', sim_time_s)
        elif all(facts[p] for p in required):
            if self.holding_since is None:
                self.holding_since = sim_time_s
            if sim_time_s - self.holding_since >= dwell:
                self._event('completed', sim_time_s)
                if final:
                    self.status = 'succeeded'
                else:
                    self.index += 1
                    self.entered_at, self.holding_since = sim_time_s, None
                    self._event('entered', sim_time_s)
        else:
            self.holding_since = None
        return self.summary()

    def _event(self, kind, timestamp):
        self.events.append(dict(kind=kind, stage=self.rules[self.index].name
                                if self.index < len(self.rules) else '__final__',
                                step=self.last_step, sim_time_s=timestamp,
                                reason=self.failure_reason))

    def summary(self):
        return dict(status=self.status, success=self.status == 'succeeded',
                    completed_stages=self.index, total_stages=len(self.rules),
                    stage_names=[r.name for r in self.rules],
                    progress=self.index / len(self.rules), failure_reason=self.failure_reason,
                    events=[dict(e) for e in self.events])


def aggregate_results(results):
    """Include failures and incomplete attempts; callers must not success-filter."""
    results = list(results)
    if not results:
        return dict(episodes=0, success_rate=None, mean_progress=None, stages={})
    names = results[0]['stage_names']
    if any(r['stage_names'] != names for r in results):
        raise ValueError('Aggregate one task stage schema at a time')
    execution_errors = sum(r['status'] == 'error' for r in results)
    results = [r for r in results if r['status'] != 'error']
    if not results:
        return dict(episodes=0, execution_errors=execution_errors, success_rate=None, mean_progress=None, stages={})
    stages = {name: dict(reached=0, completed=0) for name in names}
    for result in results:
        entered = {e['stage'] for e in result['events'] if e['kind'] == 'entered' and e['stage'] != '__final__'}
        completed = {e['stage'] for e in result['events'] if e['kind'] == 'completed' and e['stage'] != '__final__'}
        for name in entered:
            counts = stages.setdefault(name, dict(reached=0, completed=0))
            counts['reached'] += 1
            counts['completed'] += int(name in completed)
    for counts in stages.values():
        counts['conditional_success_rate'] = counts['completed'] / counts['reached'] if counts['reached'] else None
        counts['cumulative_success_rate'] = counts['completed'] / len(results)
    return dict(episodes=len(results), **({'execution_errors': execution_errors} if execution_errors else {}), success_rate=sum(r['success'] for r in results) / len(results),
                mean_progress=sum(r['progress'] for r in results) / len(results), stages=stages)
