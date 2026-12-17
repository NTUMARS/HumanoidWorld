"""Exact native identity resolution for benchmark roles, independent of controller."""
from copy import deepcopy
import hashlib
import json


def model_identity(snapshot):
    fields = ('body_labels', 'joint_labels', 'shape_labels', 'shape_body', 'joint_q_start')
    return hashlib.sha256(json.dumps({k: snapshot[k] for k in fields},
                                     sort_keys=True).encode()).hexdigest()


def unique_index(labels, name):
    matches = [i for i, label in enumerate(labels) if label == name]
    if len(matches) != 1:
        raise ValueError(f'Expected one native identity for {name!r}, found {len(matches)}')
    return matches[0]


class PhysicsBindings:
    def __init__(self, snapshot, roles):
        self.identity = model_identity(snapshot)
        self.roles = deepcopy(roles)
        self.resolved = {}
        for name, role in roles.items():
            entry = {}
            if 'body' in role:
                entry['body'] = unique_index(snapshot['body_labels'], role['body'])
            if 'shapes' in role:
                if not role['shapes'] or len(set(role['shapes'])) != len(role['shapes']):
                    raise ValueError(f'Invalid shape group for {name}')
                entry['shapes'] = [unique_index(snapshot['shape_labels'], s) for s in role['shapes']]
                if 'body' in entry and any(snapshot['shape_body'][s] != entry['body'] for s in entry['shapes']):
                    raise ValueError(f'Shape/body mismatch for {name}')
            if 'joint' in role:
                index = unique_index(snapshot['joint_labels'], role['joint'])
                starts = snapshot['joint_q_start']
                start = starts[index]
                end = starts[index+1] if index+1 < len(starts) else len(snapshot['joint_q'])
                if end-start != 1:
                    raise ValueError(f'Expected scalar articulated joint for {name}')
                entry['joint_coordinate'] = start
            if not entry:
                raise ValueError(f'Role {name} has no native binding')
            self.resolved[name] = entry

    def check(self, snapshot):
        if model_identity(snapshot) != self.identity:
            raise ValueError('Model layout changed; rebind after reset')

    def pose(self, snapshot, role):
        self.check(snapshot)
        return list(snapshot['body_q'][self.resolved[role]['body']])

    def joint(self, snapshot, role):
        self.check(snapshot)
        return float(snapshot['joint_q'][self.resolved[role]['joint_coordinate']])

    def manifest(self):
        return dict(model_identity=self.identity, native_roles=deepcopy(self.roles),
                    resolved_indices=deepcopy(self.resolved))
