"""Recoverable household milestones shared by live and recorded numeric evidence.

update() never ends a session. finish() freezes a report of the last observed
state; it does not invent another sample or extend the final dwell.
"""
from copy import deepcopy
import math

from .household_measurements import HouseholdMeasurements, conjunction

KINDS = {'pick', 'carry', 'place', 'insert', 'open', 'close', 'press_pedal', 'release_pedal', 'fact'}


def validate_specification(spec, settings):
    if spec.get('schema_version') != 1 or settings.get('revision') != 'household_v1':
        raise ValueError('Unsupported household checker version')
    stages = spec.get('stages', [])
    ids = [s['id'] for s in stages]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Unique nonempty household stage IDs required')
    dependencies = {}
    for stage in stages:
        if stage['kind'] not in KINDS:
            raise ValueError('Unsupported household predicate: '+stage['kind'])
        if stage.get('scope') not in (None, 'object'):
            raise ValueError('Unsupported household stage scope')
        if stage.get('requires_mode', 'valid') not in ('valid', 'completed'):
            raise ValueError('Unsupported household prerequisite mode')
        if stage['kind'] == 'fact':
            key = stage.get('measurement_key')
            if not isinstance(key, str) or not key or 'dwell_s' not in stage:
                raise ValueError('Fact stages require a measurement_key and explicit dwell_s')
            if '{object_id}' in key and stage.get('scope') != 'object':
                raise ValueError('Object fact templates require object scope')
        requires = stage.get('requires', [])
        if not set(requires) <= set(ids) or stage['id'] in requires:
            raise ValueError('Unknown or self-referencing stage prerequisite')
        dependencies[stage['id']] = set(requires)
        dwell = stage['dwell_s'] if 'dwell_s' in stage else settings['dwell_s'][stage['kind']]
        # Zero means the measured fact counts on the first sample that shows it (no hold time).
        if type(dwell) not in (int, float) or not math.isfinite(dwell) or dwell < 0:
            raise ValueError('Non-negative finite stage dwell required')
    done = set()
    while len(done) < len(ids):
        available = {sid for sid, deps in dependencies.items() if deps <= done} - done
        if not available:
            raise ValueError('Cyclic household prerequisites')
        done |= available
    if not spec.get('final_stages') or not set(spec['final_stages']) <= set(ids):
        raise ValueError('Known final stages required')
    final_dwell = spec.get('final_dwell_s', settings['final_dwell_s'])
    if type(final_dwell) not in (int, float) or not math.isfinite(final_dwell) or final_dwell < 0:
        raise ValueError('Non-negative finite final dwell required')
    for key, value in settings.items():
        if key not in ('revision', 'calibration_status', 'dwell_s', 'final_dwell_s'):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError('Positive finite checker setting required: '+key)
    if spec.get('repeat') not in (None, 'count', 'all_targets'):
        raise ValueError('Unknown household repetition policy')
    evidence = spec.get('evidence')
    if evidence is not None and (not isinstance(evidence, dict) or evidence.get('kind') != 'cloth'):
        raise ValueError('Unsupported household domain evidence adapter')
    if 'final_outside_region' in spec and (not isinstance(spec['final_outside_region'], str)
                                          or not spec['final_outside_region']):
        raise ValueError('final_outside_region must name a nonempty region')


class HouseholdTaskChecker:
    """One owned evaluator per episode, with an optional trusted measurement adapter."""
    def __init__(self, task, binding=None, *, parameters=None, measurements=None):
        self.task = deepcopy(task)
        self.spec = deepcopy(task['checker'])
        self.settings = deepcopy(task['resolved_execution_contract']['checker_defaults'])
        self.binding = deepcopy(binding or {})
        if self.binding.get('schema_version', 1) != 1:
            raise ValueError('Unsupported household binding version')
        if self.binding.get('task_id', task['id']) != task['id']:
            raise ValueError('Household binding/task identity mismatch')
        overrides = deepcopy(self.binding.get('thresholds', {}))
        if set(overrides) - self.settings.keys():
            raise ValueError('Unknown household threshold override')
        self.settings['dwell_s'].update(overrides.pop('dwell_s', {}))
        self.settings.update(overrides)
        validate_specification(self.spec, self.settings)
        # A task may define its own final hold (b3: 0, the final state is judged as measured).
        self.settings['final_dwell_s'] = self.spec.get('final_dwell_s', self.settings['final_dwell_s'])
        self.parameters = deepcopy(parameters or {})
        if set(self.parameters) - {'target_count', 'target_object_ids'}:
            raise ValueError('Unknown household episode parameter')
        objects = self.binding.get('objects', {})
        bodies = [obj['body'] for obj in objects.values() if 'body' in obj]
        if len(set(bodies)) != len(bodies):
            raise ValueError('Distinct object IDs must not alias one native body')
        shapes = [shape for obj in objects.values() for shape in obj.get('shapes', [])]
        if len(set(shapes)) != len(shapes):
            raise ValueError('Distinct object IDs must not share native shapes')
        allowed_parameters = {'target_object_ids'} if self.spec.get('repeat') == 'all_targets' else {'target_count'} if self.spec.get('repeat') == 'count' else set()
        if set(self.parameters) - allowed_parameters:
            raise ValueError('Episode parameters do not apply to this task')
        repeat = self.spec.get('repeat')
        self.uses_objects = any(s.get('scope') == 'object' for s in self.spec['stages'])
        self.configuration_gaps = list(self.binding.get('calibration_gaps', []))
        self.configuration_gaps += ['Unbound task role: '+name+' ('+reason+')'
                                    for name, reason in self.binding.get('missing_roles', {}).items()]
        if not self.uses_objects:
            if repeat is not None:
                raise ValueError('Repetition requires object-scoped stages')
            self.object_ids, self.target_count = [], None
        elif repeat == 'all_targets':
            targets = self.parameters.get('target_object_ids', self.spec.get('target_object_ids'))
            if targets is None:
                targets = []
                self.configuration_gaps.append('target_object_ids required')
            if not isinstance(targets, list) or not targets or any(not isinstance(x, str) for x in targets) or len(set(targets)) != len(targets):
                if targets != [] or not self.configuration_gaps:
                    raise ValueError('Nonempty unique target_object_ids required')
            self.object_ids = list(targets)
            self.target_count = len(targets) or None
        elif repeat == 'count':
            # All explicitly bound movable objects are eligible, without a toy type filter.
            self.object_ids = sorted(objects)
            self.target_count = self.parameters.get('target_count', self.spec.get('target_count'))
            if self.target_count is None:
                self.configuration_gaps.append('target_count required')
            elif type(self.target_count) is not int or self.target_count <= 0:
                raise ValueError('target_count must be a positive integer')
        else:
            self.object_ids = list(self.binding.get('role_objects', {}).get(self.spec['object_role'], []))
            if len(self.object_ids) > 1:
                raise ValueError('Single-object task requires exactly one bound object')
            self.target_count = 1
        if len(set(self.object_ids)) != len(self.object_ids):
            raise ValueError('Duplicate native object IDs')
        if self.uses_objects and not self.object_ids:
            self.configuration_gaps.append('task object bindings required')
        for oid in self.object_ids:
            if oid not in objects:
                self.configuration_gaps.append('missing object binding: '+oid)
        self._uses_domain_measurements = False
        if measurements is not None:
            from .household_domain_measurements import HouseholdDomainMeasurements
            self.measurements = measurements
            self._uses_domain_measurements = isinstance(measurements, HouseholdDomainMeasurements)
        elif self.spec.get('evidence'):
            from .household_domain_measurements import HouseholdDomainMeasurements
            measurement_spec = deepcopy(self.spec)
            if repeat == 'all_targets':
                measurement_spec['target_object_ids'] = list(self.object_ids)
            self.measurements = HouseholdDomainMeasurements(self.binding, self.settings, measurement_spec)
            self._uses_domain_measurements = True
        else:
            self.measurements = HouseholdMeasurements(self.binding, self.settings, self.spec['destination'],
                measure_arrival=any(stage['kind'] == 'carry' for stage in self.spec['stages']),
                outside_region=self.spec.get('final_outside_region'))
        self.nodes = {}
        for stage in self.spec['stages']:
            for oid in self.object_ids if stage.get('scope') == 'object' else [None]:
                key = self._key(stage['id'], oid)
                self.nodes[key] = dict(stage=stage, object_id=oid, since=None, completed=False,
                    valid=False, condition=None, completions=0, attempts=0, first_completed_at_s=None,
                    last_completed_at_s=None, entry_ready=False, reason='not_observed')
        self.last_step = -1
        self.last_time = None
        self.events = []
        self.first_success_at_s = None
        self.final_since = None
        self.success = None
        self.closed = False
        self.latest = {}
        self.initial_held = set()
        self.initial_hold_since = {}
        self.initial_hold_closed = set()

    @staticmethod
    def _key(stage_id, oid):
        return stage_id if oid is None else stage_id + ':' + oid

    def _event(self, kind, node=None, reason=None):
        self.events.append(dict(event_id=len(self.events), kind=kind, stage_id=node['stage']['id'] if node else None,
            object_id=node['object_id'] if node else None, step=self.last_step,
            sim_time_s=self.last_time, reason=reason))

    def _dependencies(self, node):
        result = []
        for dependency in node['stage'].get('requires', []):
            matches = [n for n in self.nodes.values() if n['stage']['id'] == dependency
                       and (n['object_id'] is None or node['object_id'] is None or n['object_id'] == node['object_id'])]
            field = 'completed' if node['stage'].get('requires_mode') == 'completed' else 'valid'
            result.append(bool(matches) and all(n[field] for n in matches))
        return all(result)

    def _fact(self, stage, oid):
        key = stage['measurement_key'].replace('{object_id}', oid or '')
        if key.startswith('object/'):
            value = self.latest['objects'].get(oid, {}).get(key.split('/', 1)[1])
        else:
            value = self.latest.get('facts', {}).get(key)
        if value is not None and type(value) is not bool:
            raise ValueError('Household fact must be boolean or unknown: '+key)
        if value is None:
            self.latest.setdefault('missing', []).append('Unobserved household fact: '+key)
        return value

    def update(self, snapshot):
        if self.closed:
            raise RuntimeError('Household episode is finalized')
        previous_success = self.success
        step, now = snapshot['step'], snapshot['sim_time_s']
        if (type(step) is not int or step <= self.last_step or type(now) not in (int, float) or not math.isfinite(now)
                or now < 0 or (self.last_time is not None and now <= self.last_time)):
            raise ValueError('Household samples require strictly increasing step and simulation time')
        gap = self.last_time is not None and now-self.last_time > self.settings['max_sample_gap_s'] + 1e-9
        self.last_step, self.last_time = step, now
        start_event = len(self.events)
        if gap:
            self._event('evidence_gap', reason='max_sample_gap_exceeded')
            self.final_since = None
            for n in self.nodes.values():
                n['since'] = None
                if n['stage']['kind'] not in ('pick', 'carry'):
                    n['valid'] = False
                n['entry_ready'] = False
        if self._uses_domain_measurements:
            # Temporal witnesses must begin after their necessary prerequisites.
            # This context is reconstructed from measured nodes, never a snapshot flag.
            context = {stage['id']: dict(prerequisites_complete=all(
                self._dependencies(n) for n in self.nodes.values() if n['stage']['id'] == stage['id']))
                for stage in self.spec['stages']}
            self.latest = self.measurements.measure(snapshot, stage_context=context)
        else:
            self.latest = self.measurements.measure(snapshot)
        robot = self.latest['robot_ok']
        for oid in self.object_ids:
            facts = self.latest['objects'].get(oid, {})
            held = facts.get('held')
            if self.spec.get('initially_held') and oid not in self.initial_held:
                if held is True and oid not in self.initial_hold_closed:
                    self.initial_hold_since.setdefault(oid, now)
                    if now-self.initial_hold_since[oid] + 1e-9 >= self.settings['dwell_s']['pick']:
                        self.initial_held.add(oid)
                elif held is False:
                    self.initial_hold_closed.add(oid)
                    self.initial_hold_since.pop(oid, None)
                else:
                    self.initial_hold_since.pop(oid, None)
            # An object resting inside its destination is delivered, not dropped, even while the withdrawing hand
            # still brushes it.
            # A one-sample support-contact gap must not count as a drop either.
            delivery = (facts.get('placed') is True or facts.get('inserted') is True
                        or facts.get('inside') is True)
            if held is not True and not delivery:
                for n in self.nodes.values():
                    if n['object_id'] == oid and n['stage']['kind'] in ('pick', 'carry') and n['valid']:
                        n['valid'], n['since'] = False, None
                        self._event('invalidated', n, 'grasp_lost' if held is False else 'insufficient_evidence')
        # Fixed-point topological order supports definitions authored in any order.
        ordered = []
        remaining = list(self.nodes.values())
        done = set()
        while remaining:
            group = [n for n in remaining if set(n['stage'].get('requires', [])) <= done]
            ordered.extend(group)
            done.update(n['stage']['id'] for n in group)
            remaining = [n for n in remaining if n not in group]
        for node in ordered:
            stage, oid = node['stage'], node['object_id']
            kind = stage['kind']
            obj = self.latest['objects'].get(oid, {})
            if kind == 'fact':
                condition = self._fact(stage, oid)
            elif kind == 'pick':
                condition = conjunction([obj.get('held'), obj.get('lifted')])
            elif kind == 'carry':
                condition = conjunction([obj.get('held'), obj.get('arrived')])
            elif kind in ('place', 'insert'):
                condition = obj.get('placed' if kind == 'place' else 'inserted')
            else:
                condition = self.latest['fixtures'].get(stage['fixture'], {}).get(kind)
            condition = conjunction([condition, robot])
            node['condition'] = condition
            eligible = self._dependencies(node)
            if oid is not None and self.spec.get('initially_held'):
                eligible &= oid in self.initial_held
            gate = True
            if kind in ('place', 'insert'):
                entry = conjunction([obj.get('inside', obj.get('inserted')), obj.get('released', obj.get('inserted'))])
                if entry is not True:
                    node['entry_ready'] = False
                opening = self.latest['fixtures'].get(stage.get('while_open'), {}).get('open') if 'while_open' in stage else True
                if entry is True and opening is True and eligible:
                    node['entry_ready'] = True
                if 'while_open' in stage:
                    gate = True if node['entry_ready'] else opening
                eligible = eligible or node['entry_ready']
            value = conjunction([condition, gate]) if eligible else False
            if value is True:
                if node['since'] is None:
                    node['since'] = now
                    if not node['valid']:
                        node['attempts'] += 1
                        self._event('attempt_started', node)
                dwell = stage['dwell_s'] if 'dwell_s' in stage else self.settings['dwell_s'][kind]
                if now-node['since'] + 1e-9 >= dwell and not node['valid']:
                    node.update(completed=True, valid=True, completions=node['completions']+1,
                                last_completed_at_s=now)
                    if node['first_completed_at_s'] is None:
                        node['first_completed_at_s'] = now
                    self._event('completed', node)
                node['reason'] = None if node['valid'] else 'stabilizing'
            else:
                if node['since'] is not None and not node['valid']:
                    self._event('attempt_interrupted', node, 'insufficient_evidence' if value is None else 'condition_lost')
                node['since'] = None
                persistent = kind in ('pick', 'carry') and node['valid'] and robot is not False
                if not persistent:
                    if node['valid']:
                        self._event('invalidated', node, 'insufficient_evidence' if value is None else 'condition_lost')
                    node['valid'] = False
                node['reason'] = None if persistent else ('insufficient_evidence' if condition is None or gate is None else
                                  'prerequisite_not_satisfied' if not eligible else 'condition_not_met')
        final_objects = [oid for oid in self.object_ids if all(
            n['valid'] and (n['condition'] is True if n['stage']['kind'] in ('pick', 'carry') else True)
            for n in self.nodes.values()
            if n['object_id'] == oid and n['stage']['id'] in self.spec['final_stages'])
            and (not self.spec.get('final_outside_region')
                 or self.latest['objects'].get(oid, {}).get('outside') is True)]
        global_nodes = [n for n in self.nodes.values() if n['object_id'] is None]
        global_history = all(n['completed'] for n in global_nodes)
        global_final = all(n['valid'] for n in global_nodes if n['stage']['id'] in self.spec['final_stages'])
        enough = not self.uses_objects or (self.target_count is not None and len(final_objects) >= self.target_count)
        known = (not self.configuration_gaps and robot is not None and
                 (not self.spec.get('final_outside_region') or all(
                     self.latest['objects'].get(oid, {}).get('outside') is not None for oid in self.object_ids)) and
                 all(n['condition'] is not None for n in global_nodes if n['stage']['id'] in self.spec['final_stages']) and
                 (enough or all(n['condition'] is not None for n in self.nodes.values()
                               if n['stage']['id'] in self.spec['final_stages'])))
        # An observed final pose cannot establish a missing pickup/route witness.
        # A clearly false final fact still establishes an incomplete task.
        raw_final_satisfied = all(n['condition'] is True for n in self.nodes.values()
                                  if n['stage']['id'] in self.spec['final_stages'])
        if raw_final_satisfied and any(not n['completed'] and n['condition'] is None
                                       for n in self.nodes.values()):
            known = False
        qualifies = known and robot is True and global_history and global_final and enough
        if qualifies:
            if self.final_since is None:
                self.final_since = now
            self.success = now-self.final_since + 1e-9 >= self.settings['final_dwell_s']
        else:
            self.final_since = None
            self.success = False if known else None
        if self.success and previous_success is not True:
            if self.first_success_at_s is None:
                self.first_success_at_s = now
            self._event('task_achieved')
        elif previous_success is True and self.success is not True:
            self._event('task_invalidated', reason='insufficient_evidence' if self.success is None else 'final_condition_lost')
        self.current_object_ids = final_objects
        return self.report(events=self.events[start_event:])

    def report(self, *, events=None):
        stages = [dict(stage_id=n['stage']['id'], object_id=n['object_id'], completed=n['completed'],
            currently_valid=n['valid'], condition=n['condition'], completions=n['completions'], attempts=n['attempts'],
            first_completed_at_s=n['first_completed_at_s'], last_completed_at_s=n['last_completed_at_s'],
            reason=n['reason']) for n in self.nodes.values()]
        historical = {n['object_id'] for n in self.nodes.values() if n['object_id'] is not None
                      and n['completed'] and n['stage']['id'] in self.spec['final_stages']}
        return dict(schema_version=1, checker_version='household_v1', task_id=self.task['id'],
            status=('succeeded' if self.success else 'insufficient_evidence' if self.success is None else 'incomplete') if self.closed else 'observing',
            success=self.success, evaluation_complete=self.closed, step=self.last_step,
            sim_time_s=self.last_time, first_success_at_s=self.first_success_at_s,
            current_count=len(getattr(self, 'current_object_ids', [])), historical_count=len(historical),
            target_count=self.target_count, current_object_ids=list(getattr(self, 'current_object_ids', [])),
            stages=stages,
            # How far the task got: stages in the order they were first achieved (history, not current state).
            completed_stages=[n['stage']['id'] for n in sorted(
                (n for n in self.nodes.values() if n['completed']), key=lambda n: n['first_completed_at_s'])],
            events=deepcopy(self.events if events is None else events),
            missing_evidence=sorted(set(self.configuration_gaps + self.latest.get('missing', []))),
            measurements=deepcopy(self.latest.get('measurements', {})),
            hand_contract=deepcopy(self.latest.get('hand_contract', {'status': 'not_evaluated'})))

    def feedback(self):
        """Small agent-facing view; detailed evidence stays in the audit."""
        report = self.report(events=[])
        object_final = [n for n in self.nodes.values() if n['object_id'] is not None
                        and n['stage']['id'] in self.spec['final_stages']]
        delivery_done = bool(object_final) and all(n['valid'] for n in object_final)
        ready = [n['stage']['id'] for n in self.nodes.values()
                 if not n['valid'] and self._dependencies(n)
                 and not (delivery_done and n['completed'] and n['stage']['kind'] in ('open', 'press_pedal'))]
        current_reason = next((n['reason'] for n in self.nodes.values()
                               if ready and n['stage']['id'] == ready[0] and not n['valid']), 'final_stabilizing')
        return dict(task_id=self.task['id'], current_stage=None if self.success else ready[0] if ready else '__final__',
                    ready_stages=[] if self.success else list(dict.fromkeys(ready)), current_count=report['current_count'],
                    target_count=self.target_count, success=self.success,
                    historical_count=report['historical_count'],
                    completed_stages=[dict(stage_id=s['stage_id'], object_id=s['object_id']) for s in report['stages'] if s['completed']],
                    events=deepcopy(self.events),
                    reason='insufficient_evidence' if self.success is None else None if self.success else current_reason)

    def finish(self):
        self.closed = True
        return self.report()
