"""A26 collection v2: independent world XY +/-20 cm and heading +/-15 deg.

The separate task configuration versions the initializer while preserving the
original A26 collection/evaluation configuration and physical controller.
"""
from .a26_turn_on_light import a26_turn_on_light


class a26_turn_on_light_wide20(a26_turn_on_light):
    """Same room, switch, expert, physics and native success predicates as A26."""
