"""Closed-loop test of a registered policy on task b7, GreenLinen sub-task: b7_policy_eval.py (the BlackLinen
runner, same simulation, cameras, view look, control, success measure and budget) with the b7 green v2 expert set-up:
hf://datasets/humanoid-benchmark/b7-green-clothes-hamper @22e3b833 (repo root: v2, 421 trimmed episodes; GR00T b512-trimv2
and FastWAM b7gt trained on it). Every one of the 421 episodes ran eai_clothes_pick_fine_v20.py with the same command line
apart from --port and --start (meta/sim_episodes.jsonl); that command line is EXPERT_ARGV here
(recipe D11: right hand, GreenLinen, --side right, the D11 cloth options), minus --cloth-grip-pin as for black. The
robot start draw is the black one (the green shards used the same random.Random(seed) draw: the 421 starts span x
-2.429..-2.03, y -3.178..-2.942, yaw -7.9..7.9). The dataset videos were rendered with the v2 garment look
(randomization.garment_display_colour, the same for all 421), so the live policy cameras get it too (HB_GARMENT_COLOUR).
Success: the GreenLinen off its hook, >= 0.5 of its vertices in the hamper outline, clear of both hands; BlackLinen is
the other garment (its fall is reported). Evaluation seeds 700000+ (the 421 dataset seeds are refused).

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \
      .venv_sim/bin/python evaluation/runners/b7green_policy_eval.py --policy ACT/b7green_leaddrop_b512_s4000 --seed 700000
"""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
GREEN_COLOUR = '{"GreenLinen": {"hue_deg": 18, "sat": 0.5, "val": 1.12, "drop_white_top_m": 0.25, "white_recolor": true, "dark_recolor_val": 0.4, "val_contrast": 0.3, "sat_contrast": 0.3}}'
os.environ.setdefault('HB_GARMENT_COLOUR', GREEN_COLOUR)
import b7_policy_eval as b7  # noqa: E402

b7.GARMENT, b7.OTHER_GARMENT = 'GreenLinen', 'BlackLinen'
b7.B7_INSTRUCTION = 'Walk around the right side of the black side table to the clothes stand, take the green garment off the hanger with the right hand and drop it into the laundry hamper.'
b7.B7_DATASET = ('hf://datasets/humanoid-benchmark/b7-green-clothes-hamper @22e3b833 (repo root v2: 421 trimmed episodes, '
                 'seeds 127363-129814, recipe D11)')
b7.B7_SEEDS = (127363, 127377, 127378, 127380, 127388, 127397, 127402, 127404, 127405, 127408, 127409, 127412, 127413, 127417, 127428, 127429, 127431, 127433, 127436, 127439, 127442, 127443, 127451, 127455, 127458, 127465, 127475, 127476, 127477, 127488, 127493, 127508, 127514, 127517, 127518, 127520, 127524, 127529, 127530, 127536, 127546, 127580, 127584, 127585, 127589, 127597, 127606, 127611, 127614, 127616, 127617, 127622, 127630, 127643, 127646, 127648, 127650, 127652, 127653, 127684, 127685, 127704, 127705, 127710, 127719, 127726, 127729, 127730, 127731, 127741, 127748, 127753, 127757, 127761, 127773, 127775, 127778, 127790, 127791, 127800, 127805, 127823, 127838, 127856, 127860, 127861, 127862, 127870, 127876, 127881, 127888, 127892, 127894, 127896, 127898, 127908, 127919, 127935, 127940, 127941, 128730, 128773, 128795, 128867, 128882, 128888, 128902, 128905, 128908, 128920, 128925, 128932, 128943, 128948, 128966, 128973, 128974, 128978, 128985, 129003, 127944, 127952, 127955, 127961, 127963, 127965, 127966, 127969, 127973, 128002, 128004, 128010, 128016, 128020, 128031, 128032, 128037, 128040, 128045, 128078, 128079, 128080, 128087, 128091, 128108, 128113, 128120, 128132, 128143, 128147, 128162, 128163, 128174, 128175, 128178, 128187, 128192, 128202, 128209, 128211, 128216, 128222, 128224, 128227, 128235, 128240, 128242, 128243, 128256, 128259, 128261, 128264, 128266, 128274, 128287, 128290, 128296, 128300, 128301, 128306, 128308, 128310, 128323, 128326, 128331, 128336, 128337, 128348, 128353, 128368, 128369, 128375, 128376, 128378, 128381, 128387, 128395, 128401, 128403, 128404, 128405, 128408, 128412, 128418, 128422, 128426, 128432, 128440, 128449, 128454, 128463, 128468, 128469, 128470, 128479, 128481, 128487, 128493, 128496, 128499, 128505, 128509, 128511, 128517, 128523, 128527, 128535, 128539, 128546, 128547, 128551, 128552, 128561, 128565, 128566, 128569, 128570, 128571, 128575, 128590, 128600, 128601, 128609, 128615, 128624, 128626, 128643, 128644, 128647, 128650, 128652, 128670, 128677, 128695, 128699, 128705, 128718, 128719, 128726, 128733, 128740, 128746, 128747, 128753, 128758, 128772, 128791, 128801, 128805, 128815, 128816, 128823, 128827, 128829, 128835, 128839, 128842, 128845, 128846, 128848, 128855, 128860, 128862, 128863, 128870, 128997, 129006, 129017, 129021, 129023, 129030, 129040, 129042, 129045, 129048, 129050, 129062, 129082, 129087, 129088, 129090, 129097, 129106, 129107, 129108, 129115, 129118, 129121, 129125, 129130, 129131, 129134, 129157, 129159, 129163, 129164, 129184, 129186, 129191, 129197, 129201, 129211, 129213, 129215, 129226, 129229, 129233, 129241, 129243, 129246, 129258, 129271, 129272, 129274, 129277, 129293, 129295, 129297, 129300, 129310, 129316, 129317, 129318, 129328, 129329, 129330, 129337, 129343, 129348, 129362, 129366, 129376, 129391, 129400, 129401, 129415, 129422, 129426, 129428, 129432, 129444, 129451, 129457, 129462, 129465, 129466, 129472, 129477, 129479, 129482, 129483, 129513, 129516, 129521, 129526, 129530, 129531, 129540, 129541, 129542, 129556, 129561, 129562, 129574, 129581, 129591, 129607, 129608, 129611, 129619, 129634, 129635, 129651, 129655, 129656, 129659, 129660, 129662, 129663, 129668, 129682, 129683, 129699, 129704, 129711, 129716, 129717, 129719, 129730, 129732, 129733, 129741, 129765, 129781, 129786, 129790, 129798, 129799, 129802, 129811, 129814)
b7.EXPERT_ARGV = ['--fine-speed', '.17', '--fine-correct-speed', '.17', '--fine-lateral-tolerance', '.08', '--fine-axis-only', '--fine-tolerance-far', '.06', '--dock-calm-ticks', '12', '--dock-turn-update-ticks', '25', '--fast-hand', '--face-max-off-deg', '35', '--tuck-near-m', '.45', '--grasp-elevations', '0,15', '--grasp-natural', '--grasp-min-clearance', '.03', '--release-natural', '--wrist-feedback-weight', '.25', '--wrist-feedback-limit-deg', '8', '--arm-only-raise', '--release-tilt-deg', '30', '--release-max-flex-deg', '30', '--tuck-ahead-m', '.3', '--tuck-posture', 'v7', '--release-wrist-free', '--tuck-from-walk', '--tuck-hysteresis-m', '.03', '--release-withdraw-arm', '--grasp-prefer-depth', '.03', '--lower-direct', '--lower-side', '--pre-settle-s', '2.5', '--palm-check-m', '.025', '--release-back-m', '.10', '--release-palm-down', '--outline-share', '--continuous-reach', '--orient-s', '1.6', '--approach-s', '1.4', '--fine-tolerance', '.09', '--arc-to-stance', '--arrive-turn-deg', '0', '--close-s', '.6', '--gaze', '--palm-advance-max-m', '.06', '--dock-graspable', '--arrive-right-back-deg', '10', '--walk-stand-arms', '--raise-s', '.6', '--arc-end-direct', '--dock-check-full', '--drop-toward', '.10', '--carry-over', '--drop-right', '-.04', '--face-done-m', '.25', '--stop-phase', '--end-rest-s', '1.0', '--release-max-roll-deg', '75', '--cloth-relax-top-free', '--palm-advance-once', '--arrive-speed', '.18', '--release-open-opposed', '--release-max-roll-deg', '70', '--cloth-hand-hulls', '--wrist-human-range', '--lower-margin-m', '.06', '--dock-axis-reach', '--close-force-limit', '630', '--release-open-withdraw', '--hold-closure', '.25', '--dock-stop-tolerance-m', '.007', '--grip-hold-force', '--stop-phase-wait', '--hold-confirm-s', '.5', '--hand', 'right', '--garment', 'GreenLinen', '--side', 'right', '--start-arms', 'real', '--pull-along-branch', '--pull-s', '3.0', '--cloth-grip-pin', '--cloth-option', 'bag_wall_sectors=48', '--cloth-option', 'bag_wall_sectors=48', '--drop-right', '.04', '--cloth-iterations', '12', '--cloth-option', 'depenetrate_faces=true', '--carry-over-s', '5.0', '--pull-retry-m', '.08', '--cloth-option', 'stretch_limit=1.03', '--cloth-option', 'lra=1.03', '--cloth-option', 'lra_skip_m=0.10', '--cloth-option', 'stretch_hanging=true', '--cloth-option', 'stretch_hanging_tops=true', '--grasp-depths', '.06,.07,.05', '--grasp-prefer-depth', '.06', '--cloth-option', 'tube_clear_extra_m=0.004', '--close-force-limit', '1200', '--close-force-limit', '100000', '--cloth-option', 'untangle_drape=false', '--cloth-option', 'release_hand_mu_s=1.5', '--cloth-option', 'release_hand_mu=0.05', '--grasp-z', '1.10', '--dock-stop-tolerance-m', '.010', '--cloth-option', 'release_faces_free_s=1.0', '--cloth-option', 'hand_contact_radius_m=0.0008', '--cloth-option', 'hand_contact_parts="fingers"']
b7.SUCCESS_RULE = b7.SUCCESS_RULE.replace('BlackLinen', 'GreenLinen')
_run_episode = b7.run_episode


def resolve_expert(grip_pin=False):
    argv = [a for a in b7.EXPERT_ARGV if grip_pin or a not in b7.NOT_IN_EVALUATION]
    args = b7.expert_args(argv)
    if args.garment != 'GreenLinen' or args.start_arms != 'real' or args.hand != 'right' or args.pre_settle_s != 2.5:
        raise RuntimeError(f'expert argv resolves to garment {args.garment}, hand {args.hand}: not the b7 green v2 set-up')
    options = b7.cloth_install_options(args)
    return args, options, dict(argv=argv, removed=[] if grip_pin else list(b7.NOT_IN_EVALUATION), cloth_install=options,
                               pre_settle_s=args.pre_settle_s, start_arms=args.start_arms, hand=args.hand,
                               garment_display_colour=json.loads(os.environ['HB_GARMENT_COLOUR']))


def run_episode(args, protocol, expert, cloth_options, output):
    protocol['name'] = 'b7_green_v2'
    return _run_episode(args, protocol, expert, cloth_options, output)


b7.resolve_expert, b7.run_episode = resolve_expert, run_episode

if __name__ == '__main__':
    b7.main()
