"""box_to_trolley_v2 in the factory equipment room (configs/tasks/box_to_trolley_v2_factory.yaml): the same expert,
the layout translated into the room's open floor."""
from humanoid_newton.tasks.box_to_trolley_v2 import box_to_trolley_v2


class box_to_trolley_v2_factory(box_to_trolley_v2):  # noqa: N801 (class name == task id)
    pass
