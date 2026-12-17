"""Compose trusted numeric domain evidence with household robot/fixture evidence.

The input is a physics snapshot, never agent-supplied success flags. Domain
adapters own their frozen geometry, identity and contact checks. The milestone
checker owns prerequisite history, dwell and final-state revalidation.
"""
from copy import deepcopy

from .household_measurements import HouseholdMeasurements


class HouseholdDomainMeasurements:
    def __init__(self, binding, settings, specification):
        kind = specification['evidence']['kind']
        if kind == 'cloth':
            from .household_cloth_evidence import HouseholdClothEvidence
            adapter = HouseholdClothEvidence
        else:
            raise ValueError('Unsupported household domain evidence adapter: '+kind)
        # The cloth adapter owns its particle measurements.
        # The ordinary adapter still measures native robot and fixture state.
        base_binding = deepcopy(binding)
        base_binding['objects'] = {}
        self.base = HouseholdMeasurements(base_binding, settings, specification['destination'],
            measure_arrival=any(s['kind'] == 'carry' for s in specification['stages']),
            outside_region=specification.get('final_outside_region'))
        self.domain = adapter(binding, specification, settings=settings)
        self.kind = kind

    def measure(self, snapshot, *, stage_context=None):
        result = self.base.measure(snapshot)
        measured = self.domain.measure(snapshot)
        facts = measured['facts']
        if not isinstance(facts, dict) or any(type(v) is not bool and v is not None for v in facts.values()):
            raise ValueError('Domain facts must be boolean or unknown')
        result['facts'] = facts
        result['measurements'][self.kind] = measured['measurements']
        result['missing'] = sorted(set(result['missing'] + measured['missing']))
        audit = result['hand_contract']
        audit['missing'].append('Domain grasp opening/orientation/settle sequence is not calibrated')
        if audit['status'] != 'violated':
            audit['status'] = 'unknown'
        return result
