"""Immutable names shared by physics, control and visual consumers."""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


def _unique(labels):
    result = {}
    for index, label in enumerate(labels):
        if not label or label in result:
            raise ValueError(f'Missing or duplicate label: {label!r}')
        result[label] = index
    return MappingProxyType(result)


@dataclass(frozen=True)
class ModelIndex:
    body_by_name: Mapping[str, int]
    joint_by_name: Mapping[str, int]
    shape_by_name: Mapping[str, int]
    actuator_by_name: Mapping[str, int]
    visual_prim_by_body: Mapping[int, str]

    @classmethod
    def create(cls, bodies, joints, shapes, actuators, visual_prims):
        body_map = _unique(bodies)
        missing = set(body_map) - set(visual_prims)
        if missing:
            raise ValueError(f'Bodies without visual prims: {sorted(missing)}')
        return cls(body_map, _unique(joints), _unique(shapes), _unique(actuators),
                   MappingProxyType({i: name for name, i in body_map.items()}))

    def as_dict(self):
        return {name: dict(getattr(self, name)) for name in self.__dataclass_fields__}
