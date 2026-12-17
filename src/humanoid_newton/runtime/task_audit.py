"""Append-only checker evidence beside video episodes, with deterministic replay.

The physics adapter owns the evidence and facts; this is not an agent success API.
Replay here verifies the stage machine. Recomputing facts from numeric evidence
requires the matching physics predicate adapter version recorded in metadata.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .stage_checker import StageChecker, StageRule


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


class TaskAudit:
    def __init__(self, directory, checker, metadata, initial_state):
        required = {'task_id', 'scene_id', 'environment_id', 'seed', 'bindings',
                    'configuration', 'predicate_adapter_version'}
        if required - metadata.keys():
            raise ValueError(f'Missing metadata: {sorted(required - metadata.keys())}')
        if {'body_q', 'joint_q', 'joint_qd'} - initial_state.keys():
            raise ValueError('Initial state requires body and joint positions and joint velocities')
        if checker.last_step != -1:
            raise ValueError('Audit must start before checker receives snapshots')
        self.checker = checker
        self.directory = Path(directory)
        header = dict(schema_version=1, metadata=metadata, initial_state=initial_state,
                      configuration_sha256=hashlib.sha256(encoded(metadata['configuration']).encode()).hexdigest(),
                      rules=[asdict(r) for r in checker.rules],
                      final_predicates=checker.final_predicates,
                      final_dwell_s=checker.final_dwell_s, final_timeout_s=checker.final_timeout_s,
                      max_sample_gap_s=checker.max_sample_gap_s)
        if checker.execution_errors_separate:
            header['execution_errors_separate'] = True
        text = encoded(header)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / 'metadata.json').write_text(text+'\n')
        self.stream = (self.directory / 'evidence.jsonl').open('x')
        self.count = 0

    def append(self, *, evidence, **snapshot):
        if self.stream.closed:
            raise RuntimeError('Audit is closed')
        # Validate serialization before mutating checker state.
        encoded(dict(evidence=evidence, snapshot=snapshot))
        result = self.checker.update(**snapshot)
        self.stream.write(encoded(dict(evidence=evidence, snapshot=snapshot, result=result))+'\n')
        self.stream.flush()
        self.count += 1
        return result

    def close(self):
        if not self.stream.closed:
            self.stream.close()
            report = dict(self.checker.summary(), samples=self.count,
                          evaluation_complete=self.checker.status != 'running')
            (self.directory / 'result.json').write_text(encoded(report)+'\n')


def replay_audit(directory, *, evidence_evaluator=None):
    """Replay stages, optionally recomputing packets from raw physical evidence.

    evidence_evaluator(header, evidence, checker) must be freshly constructed for
    each replay and return the complete update packet, including step/time. It
    must not read recorded facts; missing physics adapters must not be substituted.
    """
    directory = Path(directory)
    header = json.loads((directory / 'metadata.json').read_text())
    if header['schema_version'] != 1:
        raise ValueError('Unsupported audit schema')
    digest = hashlib.sha256(encoded(header['metadata']['configuration']).encode()).hexdigest()
    if digest != header['configuration_sha256']:
        raise ValueError('Configuration checksum mismatch')
    checker = StageChecker([StageRule(**r) for r in header['rules']], header['final_predicates'],
                           final_dwell_s=header['final_dwell_s'], final_timeout_s=header['final_timeout_s'],
                           max_sample_gap_s=header['max_sample_gap_s'],
                           execution_errors_separate=header.get('execution_errors_separate', False))
    count = 0
    with (directory / 'evidence.jsonl').open() as stream:
        for count, line in enumerate(stream, 1):
            record = json.loads(line)
            packet = record['snapshot']
            if evidence_evaluator is not None:
                packet = evidence_evaluator(header, record['evidence'], checker)
                if packet != record['snapshot']:
                    raise ValueError(f'Physical predicate replay differs at sample {count}')
            result = checker.update(**packet)
            if result != record['result']:
                raise ValueError(f'Checker replay differs at sample {count}')
    report = dict(checker.summary(), samples=count, evaluation_complete=checker.status != 'running')
    result_path = directory / 'result.json'
    if result_path.exists() and json.loads(result_path.read_text()) != report:
        raise ValueError('Recorded final result differs from replay')
    return report
