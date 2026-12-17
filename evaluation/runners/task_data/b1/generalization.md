# b1 generalization suite

B1 follows the [standard G1 protocol](../../../README.md#protocol-and-reporting).
A 100 + B 50 + C 50 + D 50 + E 50 = 300 rollouts per checkpoint, seeds 210000-210299, the case of each seed fixed by
its offset (`evaluation/runners/b1_generalization.py` `PIPELINE`: five blocks of 60, A 20 and B-E 10 each, every sub-kind and
every variant of a sub-kind used evenly). Runner `evaluation/runners/b1_gen_eval.py` (b1_policy_eval.py with the case
applied), the same start, budget (60 policy seconds) and success rule as the plain 50. The categories follow the
benchmark's generalization figure (b6) and b6/b7's magnitudes; ranges are drawn per seed as in the A7 suite.

Training distribution (the v2 dataset, `configs/tasks/b1.yaml`): robot start (-2.594, -4.601), yaw -90 deg (facing
the desk, -y; its left is +x, the microwave side), +-0.15 m in x and y, +-20 deg; rice ball +-5 cm in x and y,
+-20 deg; desk and microwave fixed. A case moves one quantity outside that range; every other quantity keeps the
training randomization.

| Category | Sub-kind (rollouts) | Variants | How |
| --- | --- | --- | --- |
| A visual 100 | lighting (15) | image gain 0.25 / 0.30 / 0.35 | image, after rendering (b6's `post_image`) |
| | distractors (15) | 3 sets of project objects in a row just behind the rice ball (front edges 13 cm behind the nominal ball, 8 cm behind its farthest draw; chip barrel, tea bottle, pitcher, two glaze bottles, hammer stand), off the carry path | fixed objects added to the layout |
| | floor texture (14) | wood / tiles / carpet, x -3.1..-1.2, y -5.6..-3.8 (the start area and the floor under the desk) | textured plane in the render stage |
| | colour cast (14) | cool / warm / green | image |
| | overexposure (14) | +2 EV | image |
| | noise + blur (14) | noise 10/255, blur 1 px at 224 | image |
| | camera pose (14) | head and chest mounts pitched +12 / -12 deg | render stage |
| B layout 50 | robot position (13) | right (-x) 0.25-0.40 m, left (+x) 0.25-0.40 m, back (+y) 0.25-0.50 m (0.4 m ahead is the desk); heading keeps +-20 deg | layout start, L3 xy range 0 |
| | robot heading (13) | -90 deg +25..40 / -25..40 deg; position keeps +-0.15 m | layout start, L3 yaw range 0 |
| | microwave position (12) | toward the rice ball (-x) 5-10 cm, back on the desk (-y) 10-20 cm; the success cavity moves with it | layout fixed object |
| | rice ball placement (12) | toward the microwave (+x) 8-15 cm, back (-y) 8-15 cm, front (+y) 6-9 cm; yaw keeps +-20 deg | layout instance, L1 xy range 0 |
| C geometry 50 | taller rice ball (25) | x1.5 height (444 g) | scaled asset (`tools/generalization/make_scaled_rice.py`), lifted to stand on the desk |
| | wider rice ball (25) | x1.3 in both horizontal axes (500 g) | scaled asset |
| D robot state 50 | arm posture (50) | right / left shoulder pitch -30 deg, both elbows -30 deg, arms out 20 deg, mixed (b6's five) | added to the neutral standing arms (`start_upper_body`) |
| E cross scene 50 | Kosmo (5 × 10) | 02 multi-room residence, 11 industrial equipment room, 12 open-plan office, 14 fresh produce market, 20 tiered screening room | replace the visual background, preserve the desk, microwave, rice ball and physics |

E uses five captures from the [release snapshot](../../../G1_PAIR.md).
The training room (01 EAI) is excluded from E. The world-space bounds of the
[placement table](../../../task_suites/a1/kosmo_placements.json) cover B1's x [-3.1,-1.1],
y [-5.8,-3.9] m. Use the capture-to-Z-up matrix, yaw and floor translation from the table. Keep B1's own start
and randomization. The table has zero obstacle points in that region for each selected room.
Each 60-seed block ends in two cycles through the five rooms in the order above.
The release installer verifies the five files. The placement table records the seed-to-room mapping.

Limits: E is visual only (the scene's furniture has no collision; the room's floor and lights stay). The A image
conditions act after rendering, so grey-frame (splatless) detection runs on the rendered views before them; it also
matches the darker void (about 90) of the E stage, whose splatless views the rigid-stage grey (162) misses.

