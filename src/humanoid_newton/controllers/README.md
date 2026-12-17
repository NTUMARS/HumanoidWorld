# Body controllers

These adapters track body references. They do not choose grasps, move objects,
control fingers, advance physics or record datasets.

| File | Responsibility |
| --- | --- |
| `registry.py` | Supported backends, capabilities, lazy factory and interface |
| `joint_parameters.py` | Strict named-joint parameter resolution |
| `mimiclite.py` | ROA observations, inference and policy history |
| `scalebfm.py` | ScaleBFM observations, reference FK and inference |

## Contract

- Input: 29 named body joints and a 50 Hz reference; root poses use XYZ + WXYZ.
- State: joint radians/radians per second, root WXYZ, body-frame angular velocity.
- Output: joint position targets in the caller's joint order.
- Timing: `step(0, ...)`, `step(4, ...)`, ... over 200 Hz physics.
- Reset: clear policy history, then restart step numbering at zero.
- Caller: owns PD torques, hand commands, reference generation and simulation.

ROA supports the runner's mutable reference updates. ScaleBFM caches reference
FK at construction; do not use it for the generated live-reference grasp task.
Both ScaleBFM sizes require the caller's MuJoCo reference model.

`create_reference_controller(...)` loads only the selected backend. It does not
install dependencies or download weights. Registry paths are repository-relative;
the caller resolves them against its explicit project root.

SONIC retains its separate process/DDS lifecycle under `whole_body_controller/`.
It is intentionally absent from this synchronous factory.

See [the evaluation architecture](../../../evaluation/README.md#layout).
