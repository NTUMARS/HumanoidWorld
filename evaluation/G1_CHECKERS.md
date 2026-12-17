# What counts as success in G1

Each rollout runs a task-specific rule. It can evaluate recorded events, the final state or both.
The queue reports a valid negative outcome as a failure. Infrastructure errors do not count.
A10 uses the published relaxed rule in the aggregate. All other rows use the runner's
boolean success, even if a task reward or intermediate event differs.

| Task | Scoring implementation | Required evidence and limitations |
| --- | --- | --- |
| A1 | [Microwave](../src/humanoid_newton/tasks/a1_bread_microwave.py) | Bread inside, left hand released, door kept open, props stationary and robot standing. Does not enforce release by both hands. |
| A2 | [Cup](../src/humanoid_newton/tasks/a2_checker.py) | Tray contact, position, tilt, stability, robot clear and related physical checks. Velocity is sampled at the end. |
| A3 | [Fridge](task_suites/a3/run_a3.py) | Right handle contact and opening beyond 50 degrees. Does not establish withdrawal or that the door remains open. |
| A4 | [Rack](runners/a4_policy_eval.py) | Garment held clear of rack and floor, rack upright, robot standing. Compare only runs using the same grip assistance. |
| A5 | [Box](runners/task_policy_eval.py) | Box centred over platform with height, load, tilt, release, stationary trolley and standing conditions for five consecutive samples. |
| A7 | [Cabinet](task_suites/a7/run_a7.py) | The policy branch uses final angle below two degrees. Right palm use and withdrawal are not required. |
| A8 | [Dial](../src/humanoid_newton/tasks/a8.py) | The [instruction and score](../configs/tasks/a8.yaml) both target Med. The first qualifying frame requires 90 ± 10 degrees, the right hand off the dial and the robot standing. |
| A9 | [Pedal](../src/humanoid_newton/tasks/a9.py) | Lid open at least 45 degrees for a second, left foot on pedal, pedal angle, standing and pelvis speed checks at verdict time. |
| A10 | [Trolley](a10_dr/score.py) | Alignment within 10 cm, lateral displacement within 15 cm, remaining physical checks except release. The runner uses 5 and 8 cm internally. |
| A11 | [Carton](task_suites/a11/report.py) | Table support, projection coverage, release, foot checks and standing. Upright angle is recorded without a pass threshold. |
| A12 | [Parcel](task_suites/parcel/checker.py) | Passage, clearance, retention, impact and posture checks. The impact limit is 100 N. Incidental contact can pass. |
| A20 | [Basket](runners/basket_policy_eval.py) | Target table carries load, no competing support or right-hand load, props static at the required terminal sample. |
| A29 | [Drawer](../src/humanoid_newton/tasks/a20_drawer_close.py) | Contact, closed gap held for 0.3 s, hands withdrawn, other drawers and cabinet stable, standing. |
| A30 | [Umbrella](runners/a30_policy_eval.py) | Tip inside and below rim, tool and stand angles, standing, right finger opening as release proxy. |
| B1 | [Microwave](runners/b1_policy_eval.py) | Rice ball in oven, release and door outcome. Does not require the instructed left hand to perform the pickup. |
| B5 | [Chair](runners/b5_cohort_eval.py) | Sustained two-hand grip, forward push, insertion, support, upright pose, release and settling. Centring and yaw checks are disabled. |
| B6 | [Bin](runners/b6_policy_eval.py) | Can centre within bin bounds below rim, both hands clear. Does not require lid closure. |
| B7 black | [Laundry](runners/b7_policy_eval.py) | Black garment free, at least half of vertices inside the hamper outline and hands clear. B2 uses the displaced hamper. |
| B7 green | [Laundry](runners/b7green_policy_eval.py) | Same geometric rule for the green garment. Recompute B2 after the coordinate correction. |
| B8 | [Wiping](runners/b8_policy_eval.py) | Grasp, full stain removal, release after cleaning, other props static and robot standing. Contact time contributes to removal. |
| B17 | [Tray](../src/humanoid_newton/tasks/tray_carry_bar.py) | Tray corners, height, inclination, cups inside and upright, settling, release and standing. Support is inferred geometrically. |
| C6 | [Bottle](runners/c6_policy_eval.py) | Upright bottle on table footprint and hands clear. The separate task reward tracks additional conditions. |

A passing outcome alone does not demonstrate that every natural-language instruction was followed.
These are the inherited rules, with an updated B7 coordinate frame. Record the code revision and
checkpoint revision with every comparison. Use a fresh results root for older B7 or C6 results.
