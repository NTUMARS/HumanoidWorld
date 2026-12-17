# C6 bathroom bottle transfer

The suite has 300 fixed cases. Its 120-second policy budget and outcome checker replace the older plain-only task runner.
Start a new results directory for this protocol.

| Condition | Cases | Change |
| --- | ---: | --- |
| plain | 50 | Training randomization of the bottle and initial robot pose |
| A | 100 | Lighting, distractors, floor appearance, colour, exposure, noise and blur, camera pitch |
| B | 50 | Robot position or heading, initial bottle placement or door opening |
| C | 50 | Bottle size multiplied by 1.15 or 0.85 |
| D | 50 | Initial arm posture |

The suite uses one home scene, with no E category. The 50 plain scene seeds are 180000–180049.
The 250 generalization seeds are 190000–190249, interleaved in five blocks.
The inference seed is the position in the full table plus 42, starting at 42.
The runner validates the case ID, seed and variant against the generated pipeline.

The reported policy success requires the bottle on the dining table footprint with its
base within 1 cm of the table top, tilt at most 10 degrees and neither hand touching it.
The task reward, door and interaction events are separate diagnostics.
The terminal policy score alone does not establish the order of opening, picking and placing.

From the repository root with a prepared environment and an explicit checkpoint, run one case.

~~~bash
"$HB_PYTHON" evaluation/run.py --task c6 --policy FLASH/c6_b512_s12000 \
  --category A --n 1 --workers 1 --results results/c6-check
~~~

Omit both the category and count to select all 300 cases. To validate the case table on CPU,
run `"$HB_PYTHON" -m unittest evaluation.test_reporting.FixedC6`.
