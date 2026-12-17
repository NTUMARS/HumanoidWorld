"""Hanging garments as simplified VBD cloth coupled to the simulated G1 in the eai scene runtime.

Real-time design (benchmark and collection must run in real time; keep appearance and handling):
- physics on a coarse mesh per garment (garment_coarse.py: 600 vertices; geodesic clusters of the package mesh);
  display rebuilds the package's fine mesh from it, so the splat binding (Garment.deform) is unchanged;
- hanging: the gathered top (the package's pinned top vertices and coarse neighbours within 3 cm) rests on its
  stand hook (a 6 cm branch, 6 mm radius, rising 21 deg to its tip). A garment is frozen (no particle simulated)
  until a hand comes within `wake_distance_m`, then hangs by `HookSupport`: each top vertex may rise off its hung
  rest position (perpendicular to the branch) or slide along the branch towards the tip, never drop, sideways or
  back into the trunk (the gathered top moves as one piece, every top vertex taking the
  garment's mean lift and slide, so lifting the top lifts it whole; the garment is starched linen,
  ShapeKeeper below, so lifting it in the middle lifts its top too). It comes off the stand (free)
  only once every top vertex has either cleared the top of the
  branch or passed its tip: the hand must lift the garment and pull it out, as on the real stand; touching, holding
  or pulling it down does not release it. Pure contact on the coarse mesh does not hold: the 4 cm coarse edges slid
  off the branch within 1.2 s, with or without a branch capsule (eai_cloth_hook_test.py). `held` counts
  the checks with an opposed hold (thumb or palm against a finger, mean contact normals at least
  `pinch_opposition_deg` apart, index and middle closed to `hold_closure`): the caller's enclosure confirmation.
  Released garments stay simulated;
- grip pin (`grip_pin`, off by default): with one-way coupling a closing hand meets no cloth, so its
  fingers close as on air and squeeze the fabric out of the pinch (b3 AURA replays: 6 vertices between thumb and
  fingers at the close, none 1 s later, whatever the friction or contact radius). Once `held` reaches `hold_checks`,
  the vertices then in contact with both the thumb side (thumb or palm) and the finger side of that hand become
  kinematic in the palm frame (the package's pinning: ACTIVE cleared), as the fabric between real fingers stops them
  and friction holds it; they are released when that hand opens below `hold_closure`. No load limit. The fabric
  also stops the fingers (the caller's hand targets: eai_clothes_aura_eval.py --cloth-grip-pin), so a caller that
  stops them gives the commanded closure (`command_closure`): the measured one rests on the stop;
- cloth meets only the hands, the stand's exact visible mesh, thin boxes on the hamper bag's fitted outline
  (bag_walls) and the floor (edges and triangles too, except against the stand: vertices only);
- MuJoCo steps every rigid body on the full model (native SONIC order); VBD then moves the particles against the
  bodies' new poses, `iterations` per physics step, with garment self contact. One-way coupling, as Newton's
  robot-cloth example: the garment does not push back on the robot. `install()` routes the scene's soft-volume
  hooks here (the sofa seat then stays rigid) and applies the scene instances' `mass_kg`.
- The step is GPU-launch bound, not particle bound (one or two garments awake cost the same): per iteration VBD
  launches its kernels once per colour group. eai_cloth_speed.py measures settings.

Material values are the package's (linen, 0.25 kg) on the coarse mesh; the hand-cloth friction (callers'
`--cloth-friction`, default 1.0) is not calibrated.
"""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

import garment_coarse

REPO = Path(__file__).resolve().parents[2]
CLOTHES = REPO/'assets/bundles/user/ekrar_hanging_clothes_v7/Newton_EKRAR_Straight_v7'
SETTLED = REPO/'assets/bundles/user/eai_clothes_task_001/settled_garments.npz'  # from a re-hang run
# HB_SETTLED (default unset = the above): another settled-hang file of the same layout (B7 green: the
# collar moved out along its hook to wrap the tip, as the real shirt's does); the expert script writes it to the
# run's settled.txt, from which the render and audit scripts set it again
if os.environ.get('HB_SETTLED'):
    SETTLED = Path(os.environ['HB_SETTLED'])
STAND, HAMPER = 'ekrar_hanging_clothes', 'beige_hamper'
HAMPER_ASSET = 'object:project:eai_beige_hamper_001'
GARMENT_ASSET = 'object:project:eai_ekrar_hanging_clothes_001'  # its garment_measurements: the real garments' measurements
# Rigid contacts of the clothes task's props (no penetration between the robot and the stand or the
# hamper; with MuJoCo's default soft contact the left knee went 7.1 mm into the hamper's colliders while pushing it): the hands' hard contact (engine/scene_builder.py), and a large solmix so a pair with the
# robot's default-soft links uses the prop's values. The task adds them to its physics profile (contact_overrides).
PROP_CONTACT_OVERRIDES = [
    {'body': f'/objects/{name}($|/)', 'solref': [.005, 1.], 'solimp': [.9, .99, .0001, .5, 2.], 'solmix': 100.,
     'reason': f'{name}: hard contact against the robot (clothes task, 2026-11-04)'}
    for name in ('ekrar_hanging_clothes', 'beige_hamper')]
STAND_CONTACT = 'EKRAR_ExactClothContact'  # shape label of the stand's exact visible mesh (cloth contact only)
STAND_CAPSULE = 'EKRAR_ClothCapsule'  # label stem of the stand's tube capsules (cloth contact only)
STAND_CAPSULES = REPO/'assets/objects/project/eai_ekrar_hanging_clothes_001/cloth_capsules.json'  # package frame
HOOK_CLEAR_M = .025  # stand triangles this close to a garment's hook axis: vertex contact only (HookSupport)
# Stand cloth-contact SDF as the package builds it (ekrar_scene.add_to_builder: 1 mm voxels, +-1.5 cm band). Newton's
# default (64 cells along the longest side) gave 2.8 cm voxels on the 1.8 m stand, as wide as its 2.8 cm tubes:
# vertices and surface samples went through them.
STAND_SDF_VOXEL_M, STAND_SDF_BAND_M = .001, (-.015, .015)
PROP_WAKE_M, PROP_WAKE_DEG = .001, .1  # stand or hamper motion that wakes a frozen garment (ClothSolver._prop_motion_wake)
HOOK_FRICTION = float(os.environ.get('HOOK_FRICTION', .4))  # linen on the stand's painted steel tube (align with the
# real materials; cotton/linen on steel is tabulated at 0.3-0.4). The package's generic cloth value was 0.65 (ekrar_scene.add_to_builder);
# under the one-piece rail friction it held every take-off. Env override for experiments.
# A hung garment nobody pulls does not walk off its hook (GreenLinen, woken by the approaching hand, crept
# 2.6 cm along its branch in 1.3 s with no lift and no pull and came off; the real one,
# draped the same way over the front leg, stays: its weight's static friction, 0.65 x 2.9 N, beats the drape's pull).
# The rail's friction is in displacement units (the pressed displacement per cloth step), so a resting top (lift under
# HOOK_LIFT_FREE_M) gets a pressed floor HOOK_REST_PRESS_M standing for the weight: between the drape's creep (0.23 mm
# a step before friction, measured in replays: 0.1 mm net with no floor, 0.07 with 0.25 mm) and the
# operator's pull-off (15-27 cm in 1.2-2 s, 0.6-1.1 mm a step). Lifted further the loop is off the branch and slides
# freely. Tried and dropped: a 4 mm floor (ate every pull), g dt^2 = 0.25 mm (the creep went on at 0.07 mm a step),
# "no slide unless a hand is near" (the hand was near, not pulling).
HOOK_LIFT_FREE_M = .01
HOOK_REST_PRESS_M = .0006
# hook-loop friction (cloth on the hook capsules, hook_mode 'loop'): linen on a smooth painted steel branch, about
# 0.3-0.4, set as the effective coefficient (Newton mixes cloth and shape as sqrt(cloth*shape)); with the cloth's 2.0
# and the stand's 0.65 (1.14) a pull towards the robot could not slide the collar off
HOOK_LOOP_MU = .35
# 600 physics vertices per garment (2.5 cm edges) at 15 VBD iterations: hangs as 250 did at 10 and stays real time
# (1.6x, eai_cloth_speed.py); chosen with the linen display (cloth_linen_display.py)
ITERATIONS, COARSE_VERTICES = 15, 600
DRAPE_VIEW_ABOVE_PELVIS_M = .45  # drape viewpoint above the robot's start pelvis (its torso cameras, ~1.24 m)
DRAPE_COVER = .8
DRAPE_YAW_DEG, DRAPE_SWING_DEG, DRAPE_STEP_DEG = 90., 80., 4.  # swing_off_stand's drape turns (beside its own grid)
DRAPE_SETTLE_S = 30.
DRAPE_TOP_FADE_M = .15  # the drape turn grows from 0 at the pinned top to its full angle this far from it  # settle_hang's length after a drape  # swing_off_stand's drape: share of a threaded tube inside the garment's outline its cloth must hide
TUBE_EDGE_ROUNDS = 3  # tube_edge_clear passes per cloth step (each end takes the mean of its edges' moves)
SHAPE_CONTACT_NORMALS = 24  # contact normals kept per particle for ShapeKeeper's pull (ClothSet.shape_each_contact): a
                           # draped particle had 17-20 records (vertex, edges, faces)
FROZEN, HANGING, FREE = 'frozen', 'hanging', 'free'
HAND_PARTS = ('thumb', 'index', 'middle', 'ring', 'pinky', 'base_link')  # INSPIRE link name stems, palm last


def is_robot(label):
    """Robot shape and body labels start with 'g1/' (MJCF import) or contain '/g1/' (USD paths)."""
    return label.startswith('g1/') or '/g1/' in label


def _package():
    os.environ.setdefault('CLOTH_RUNTIME_DIR', str(REPO/'cache/eai_clothes_runtime'))
    if str(CLOTHES) not in sys.path:
        sys.path.insert(0, str(CLOTHES))
    # The bundle's __pycache__ is part of the pinned asset release: never rewrite it (a rewrite makes `run.py --check`
    # report the scene:eai_room_fridge_001 assets as modified for every task in that room).
    write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        import ekrar_scene
        import newton_clothes
    finally:
        sys.dont_write_bytecode = write_bytecode
    return ekrar_scene, newton_clothes


@dataclass
class ClothSet:
    garments: list                 # package Garment objects (fine mesh, stand frame) for materials and display
    coarse: list                   # garment_coarse.CoarseGarment per garment (physics mesh)
    rotation: np.ndarray           # stand frame -> world
    translation: np.ndarray
    stand_vertices: np.ndarray     # exact visible stand mesh, world
    stand_faces: np.ndarray
    start_positions: list          # settled hang per garment, coarse vertices, world
    hamper: dict                   # bag stand-in: centre, yaw, half extents (world)
    cfg: dict
    friction: float
    coarse_vertices: int = COARSE_VERTICES
    iterations: int = ITERATIONS
    substeps: int = 1                   # cloth substeps per physics step (contacts once per step): 2-4 keep a
                                        # pulled garment from stretching 4x near the hand
    hooks: list = field(default_factory=list)  # per garment: the stand hook it hangs on (start, end, radius_m), world
    self_contact_within: bool = False   # also within one garment, so a grasped garment bunches up instead of folding
                                        # through itself; off: between garments only, as below
    self_contact: bool = True           # garment-garment contact, between garments only: within one
                                        # coarse garment VBD's contact locked a vertex for seconds (eai_cloth_hook_test)
    full_surface_contact: bool = True   # edge/face vs SDF contact (keeps fingers from slipping between vertices)
    hand_depenetrate: bool = True       # after each cloth step, a particle inside a hand collision hull is put back
                                        # outside it (_hand_depenetrate): kinematic fingers closing on the
                                        # garment (one-way contact) pressed coarse vertices into finger hulls (up to 6, in
                                        # 70 % of the hold frames) and the opened hand kept the fabric threaded for over a
                                        # second; False: off
    depenetrate_entry: bool = False     # hand_depenetrate leaves by a face the particle was outside of at the step start
                                        # (relative to the hull then: the side it came from) instead of the shallowest
                                        # face; False: the shallowest face, which can put it on the link's far side
    depenetrate_faces: bool = False     # also a cloth triangle a hand hull's axis passes through (its corners all outside
                                        # the hull: a coarse triangle across a finger) moves off it along its normal, to
                                        # the side the hull was on at the step start (_face_depenetrate); False: corners only
    release_thumb_free_s: float = 0.     # at the grip release the opening hand's thumb lets the cloth through this long
                                        # (_thumb_free: Newton contact, hand_depenetrate and face_depenetrate):
                                        # the coarse cloth threaded on the thumb stayed hung on the opened hand
    release_hand_mu_s: float = 0.        # at the grip release the opening hand's cloth friction is release_hand_mu
    release_hand_mu: float = .05         # this long (_hand_slip): the 4 mm coarse cloth wedged
                                         # in the 3 mm finger gaps stayed on the opened hand; contact stays on
    grip_pin_nearest: bool = False      # the grip pin attaches each pinched particle to the hand link it touches (a
                                        # finger first) instead of the palm (_pin_bodies): the
                                        # fingers closing on swept into palm-fixed pins (2-5 mm in the links)
    release_faces_free_s: float = 0.     # at the grip release the opening hand's face_depenetrate segments are off
                                         # this long (_faces_free): threaded triangles kept the
                                         # garment on the opened hand; vertex contact stays on
    grip_pin_clear_m: float = 0.         # at the grip pin, pinched particles inside a hand hull leave it to this far
                                         # outside first (_pin_clear): inactive pins are never
                                         # depenetrated and stayed 2-3 mm inside the fingers all carry
    grip_pin_reclear: bool = False      # at every grip update pinned particles inside a hand hull are moved out and
                                        # re-pinned (_pin_clear): the fingers moving after the pin
                                        # held a palm-fixed pin 3 mm inside the ring finger to the release
    depenetrate_faces_after: bool = False  # with depenetrate_faces: the face pass again after the vertex pass
                                        # (the thumb stayed threaded through a coarse triangle from the take-off)
    depenetrate_skeleton: bool = False  # with depenetrate_faces: the finger bones too (_skeleton_segments:
                                        # one triangle stayed across a fingertip or the thumb 0.3-0.8 s after the
                                        # hand opened, between the hull axes); False: the hull axes only
    contact_share: bool = False         # each particle carries one share of the contact stiffness and damping per shape
                                        # (_contact_share): Newton gives every vertex, edge and face record
                                        # the full law, so a particle met a finger about 18 times over (up to 45 kN on
                                        # one link; 6 kN shared). Off by default: shared, the stand tubes' contact also
                                        # fell 9-14x and coarse GreenLinen edges sank 1.2 mm into a leg tube in the start
                                        # hang (zero-penetration rule). False: Newton's records as they are
    stretch_limit: float = 0.           # after each VBD step no edge of a garment off the hook stays longer than this
                                        # times its rest length (_stretch_edges, Jacobi projection, `stretch_iterations`
                                        # passes): woven cotton stretches 1-3 % under a few newtons, the
                                        # carried coarse garment up to 49 %, and the garment package v13
                                        # limits its edges to 1.015. Not while it hangs: HookSupport moves the hooked
                                        # top kinematically, and pulled by the limit it slid off the hook unloaded,
                                        # held still the limit anchored the garment to the hook against the hand.
                                        # 0: off
    stretch_iterations: int = 10
    lra: float = 0.                     # (the garment stretched far longer than real linen):
                                        # long-range attachments from the grip pins - while held no particle is farther
                                        # from its geodesically nearest pinned particle than lra x their rest geodesic
                                        # distance (the settled hang's edge length where longer); one kernel a cloth
                                        # step, inelastic (only the outward velocity relative to the pin goes). The edge
                                        # projection (stretch_limit) needs about one pass per edge between hand and hem;
                                        # this is one. 0: off
    lra_skip_m: float = 0.              # particles within this geodesic distance of the pins are not attached (lra):
                                        # pulled straight at a pin inside the fist the cloth round the hand went
                                        # through the fingers and stayed threaded on the opened hand
    cfg_set: dict = field(default_factory=dict)  # package physics_config values this run overrides, e.g. {"tri_kd": .1}
                                        # (empty: the package's)
    depenetrate_inelastic: bool = False  # hand depenetration as an inelastic contact: the
                                        # pushed particle takes the hull's normal velocity if it was slower, instead of
                                        # gaining push/dt (an outward kick, then back: chatter); the face pass removes
                                        # only the velocity against its push. False: off
    stretch_hanging: bool = False       # (the garment stretched far longer than real linen
                                        # can - hook-phase edge strain p99 1.3-2.2, max 3.5): the stretch limit also
                                        # acts while the garment hangs. Its hook tops (pins and hook bunch, which
                                        # HookSupport moves) are held in the projection, so the limit never drags the
                                        # top along the hook, and each edge may keep at least
                                        # its length in the settled hang (the approved start look; no jump on waking).
                                        # False: off the hook only
    stretch_hanging_tops: bool = False  # with stretch_hanging: True lets the projection move the hook tops too (a pull
                                        # drags the collar along the hook, HookSupport keeps it on the rail; the band
                                        # under the hook stretched to 1.5-1.8 at take-off with them held)
    stand_capsules: bool = True         # cloth meets the stand's tubes as capsules (vertices, edges and faces) and
                                        # the garments' hooks as the exact mesh (vertices: the
                                        # stand is a few sticks); False: the exact mesh everywhere, vertices only
    hook_mode: str = 'rail'             # HookSupport: 'rail' (rest + slide + lift, no sideways motion), 'contact'
                                        # (top vertices against the branch) or 'loop' (hook_loop)
    loops: list = field(default_factory=list)           # per garment ('loop'): points (world) and faces (garment +
                                                        # loop indexing), appended after the garment's vertices
    loop_particles: list = field(default_factory=list)  # per garment: global particle indices of its loop
    fill: bool = False                  # garment_fill: the layers inside each garment as soft tetrahedra (the
                                        # garment is folded over several times, so it has thickness
                                        # and some stiffness; lifted a little above its middle the whole of it comes
                                        # up, but it is no board). The scan is the closed outside of that bundle
                                        # (10-25 cm across), the package mesh only its hollow skin.
    fill_spacing_m: float = .035        # interior point spacing
    fill_young_pa: float = 3000.        # Neo-Hookean filling: Young's modulus and Poisson ratio
    fill_poisson: float = .3
    fill_damp: float = 0.
    fill_mass_fraction: float = .5      # share of the garment's mass in the filling (by volume); the rest in the skin
    fills: list = field(default_factory=list)  # per garment ('fill'): interior points (world), tets and rest (all of
                                               # the garment's particles, garment-local), n = skin + loop particles
    drape_view: np.ndarray | None = None  # swing_off_stand's drape viewpoint (world); load_cloths: the robot's start
    draped: bool = False                # set by swing_off_stand: a garment was turned to drape over its tubes
    untangle_drape: bool = True         # swing_off_stand's drape (the garment turned over the tubes it was threaded on,
                                        # the turn fading in below the top); False: the smallest rigid clearing turn
                                        # (B7 green: the -40 deg drape twisted it; the real shirt hangs
                                        # behind the front leg)
    untangle_stand: bool = True         # settle_hang first takes the garments off the stand's tubes (swing_off_stand).
                                        # The package's settled hang threads GreenLinen on the
                                        # front leg (z 0.96 and 1.10 m), visible all run in every rollout; turned
                                        # 6 deg about its hook, the 8 s settle ends at 0.07 cm/s
    tube_edge_clear: bool = True        # after each cloth step no garment edge stays closer to a stand tube's axis (and
                                        # a hook's: only a hanging garment's collar edges stay on its
                                        # own hook; BlackLinen's own hook pierced 2-19 body edges and 38-64 opaque splats
                                        # while it was pulled off) than its radius +
                                        # half the contact radius (_edge_off_tubes):
                                        # ShapeKeeper pulling a garment that lay crumpled on the floor towards its hung
                                        # shape dragged 2.5 cm edges up to 7 mm into the front leg's foot past their
                                        # contacts (without ShapeKeeper at most 0.4 mm). The front leg then holds back a
                                        # garment the hand drags across it (2.5 cm edges slid through the leg without
                                        # it); False: off
    tube_clear_extra_m: float = 0.      # tube_edge_clear keeps the edges this much further off the
                                        # stand's tubes (not the hooks): the fine mesh lies a normal offset off the coarse
                                        # cloth (GreenLinen p99 6.7 mm), up to 5.5 mm inside a leg tube all through the
                                        # hang with the coarse edges 1 mm off it. 0: none
    hook_clear_tubes: bool = True       # HookSupport's placed top vertices kept out of the stand's tubes (_hook_off_tubes);
                                        # False: off
    garment_mass_kg: dict = field(default_factory=dict)  # per garment: its mass (load_cloths: the measured masses,
                                        # GARMENT_ASSET); a garment not listed: the package's 0.25 kg
    body_contact: bool = True           # cloth meets every robot link's collision shapes (convex hulls), not only the
                                        # hands' (the carried BlackLinen passed 41 mm into the left hip roll
                                        # link; no penetration is allowed between any of the
                                        # garments, the stand, the hamper and the whole robot); False: the hands only
    hand_hull_contain: bool = False     # the hands' cloth-contact hulls CONTAIN the exact collision meshes: the importer's
                                        # 64-vertex hulls are inscribed (their vertices are
                                        # a subset), so the exact hull - the rendered hand and the audit's - reached up
                                        # to 7.5 mm (palm) / 3 mm (fingers) outside the shape the cloth met and the
                                        # hand depenetration pushed to: cloth resting on the sim hull read 2-4.6 mm
                                        # inside the hand (191 of 2057 runs failed on that alone). True: 64
                                        # farthest-point samples of the exact hull, each face plane pushed out until the
                                        # whole exact hull is inside (_containing_hull; about 240 vertices, the same
                                        # ~124 planes, at most 4 mm beyond the exact hull); cloth contact is by SDF, so
                                        # the step cost stays. False: off
    hand_hulls: bool = True             # cloth meets each hand mesh's convex hull, the solid MuJoCo's rigid contacts
                                        # use (one collision shape for both); False: the vendor meshes
    wake_distance_m: float = .10
    pinch_opposition_deg: float = 110.
    hold_checks: int = 3                # consecutive checks (check_every steps apart) the opposition must last
    hold_closure: float = .35           # index/middle flexion (fraction of range) a holding hand must have
    check_every: int = 10
    grip_pin: bool = False              # fabric caught in a confirmed pinch follows the palm (module docstring)
    bag_rim_m: float = 0.               # cloth-only rim round the bag's top (bag_rim): capsule radius; 0: none (under test)
    bag_wall_m: float = .01             # cloth-only hamper bag walls and bottom: thickness, outwards and down from the
                                        # bag outline (bag_walls)
    bag_wall_inset_m: float = 0.        # bag_walls' inner faces (and the bottom's top) this far into the bag, the outer
                                        # faces kept (B7 green: a fine vertex of the garment lying against the
                                        # wall sat in the audit's 1 cm wall band after the drop); 0: on the outline
    bag_wall_sectors: int = 16          # bag_walls' wall boxes per height band: 16 are chords over 3 of the
                                        # fit's 48 directions, 0.3-2.7 cm off the outline either way, so a garment lying
                                        # against the wall sat up to 2 cm inside the visible (scanned) bag wall;
                                        # 48 follow the outline but move BlackLinen's start hang
                                        # about 1 cm (its hem hangs over the bag)
    bag_edge_rim: bool = True           # after each cloth step a garment edge through the bag wall below its top is
                                        # lifted onto the top (_edge_over_wall): with vertex, edge and face
                                        # contacts 2-2.5 cm edges slid down through the 1 cm wall with both ends on its
                                        # faces (with and without ShapeKeeper); False: off
    hand_feedback: bool = False         # two-way hand-cloth contact (HandFeedback): the cloth's
                                        # contact forces act back on the hand links; False: one-way
    shape_relax_s: float = 0.           # ShapeKeeper (starched linen); 0: plain VBD cloth
    shape_first: bool = True            # ShapeKeeper before VBD, after the contact detection and contact-aware (never
                                        # into a touched surface), so contacts have the last word (applied
                                        # after VBD it pulled a garment lying in the hamper through the bag's bottom and
                                        # walls); False: after VBD, contact-blind
    shape_each_contact: bool = True     # the contact-aware pull drops its part into each of a particle's contact normals
                                        # (up to SHAPE_CONTACT_NORMALS), not only into their mean: an edge
                                        # draped over the bag wall's top touched its top (up) and side (out), the mean
                                        # (45 deg) left the pull down along the wall, and the 2.2 cm edges slid down
                                        # through the 1 cm wall; False: the mean only
    shape_cluster_m: float = .25        # ShapeKeeper cluster radius
    hook_rigid_top: bool = True         # HookSupport.rigid_top; False: each top vertex on its own
    hook_grip_mu: float = -1.           # (the garment stretches far more than real cloth
                                        # when grabbed): the rail friction of a garment caught in a grip pin, until the
                                        # pin is released (the hand's pull beats the top's friction; held, the position-
                                        # level friction, its press counting the sideways pull, kept the top on the hook
                                        # while the band to the hand stretched up to 2.9x). < 0: HOOK_FRICTION
    ranges: list = field(default_factory=list)  # global particle range per garment
    tri_ranges: list = field(default_factory=list)   # triangle range per garment
    edge_ranges: list = field(default_factory=list)  # bending edge range per garment
    pins: list = field(default_factory=list)    # global pinned particle indices per garment
    bunch: list = field(default_factory=list)   # per garment: the gathered top round its hook beyond the pins (hook_bunch)
    hook_bunch_m: float = .035          # hook_bunch: the gathered top rides the hook with the pins: start vertices within
                                        # this of the branch axis (the hook's tip came out of BlackLinen's
                                        # top while the hand dragged the body: the 4
                                        # vertices over the tip, 1.6 cm beyond the nearest pin, slid 2-4.5 cm back along
                                        # the branch; the real tip sits inside the gathered collar). 0: the pins alone
    hook_bunch_past_tip_m: float = .015  # hook_bunch: along the branch up to this past the tip
    collar_slide_m: dict = field(default_factory=dict)  # per garment name: its start hang's top
                                        # round the hook (pins included) slid out along the branch by this, fully within
                                        # 3 cm of the branch, fading out by 10 cm: the collar over the tip without
                                        # stretching it (collar_over_tip_m alone pulled the pins off the hook). {}: none
    collar_over_tip_m: dict = field(default_factory=dict)  # per garment name: its start hang's
                                        # gathered top round the hook moved out along the branch by this, at most to
                                        # hook_bunch_past_tip_m - 2 mm past the tip, so the hook bunch rides over the tip
                                        # (the real green collar wraps it; the simulated top ended 0.8-2.2 cm short).
                                        # {}: none
    relax_top_free: bool = False        # off the hook, the top band's bending back to the body's (see set_state)
    hand_shell_mu: float | None = None  # cloth friction of the INSPIRE fingers' hard shells (ClothSolver._hand_shells)
    hand_cloth_mu: float | None = None  # effective friction of every hand shape against cloth (ClothSolver._hand_cloth:
                                        # hand-cloth friction alone, stand, bag and floor unchanged);
                                        # None: sqrt(friction x 1.0), 1.41 at the cloth's 2.0
    hand_contact_radius_m: float | None = None  # cloth-hand contact distance (ClothSolver._hand_contact_radius)
    hand_contact_parts: str = 'shells'  # ... on the finger 'shells', the four 'fingers' (shells and rubber) or 'all'
    body_bending: list = field(default_factory=list)  # per garment: first edge, body (ke, kd) and rest angles
    start: int = 0
    stop: int = 0

    def to_world(self, points):
        return np.asarray(points, float)@self.rotation.T+self.translation

    def to_stand(self, points):
        return (np.asarray(points, float)-self.translation)@self.rotation


def stand_frame(stand):
    """The stand package frame in the world for a scene instance: the instance pose times the stand body's own pose in
    its USD (`/World/EKRAR`: -4 mm, -1.01 deg yaw, levelling tilt). The package's stand mesh, capsules, hooks and
    settled garments are in that body frame; the instance pose alone would put the cloth colliders, the hooks and the
    garments up to 9 mm (the feet) off the visible and rigid stand. Returns
    (rotation matrix, translation)."""
    from pxr import Usd, UsdGeom
    from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file
    path = REPO_ROOT/stand['adapter_usd'] if stand.get('adapter_usd') else asset_file(stand['asset_id'], 'newton_usd')
    stage = Usd.Stage.Open(str(path))  # held: a prim of a released stage is invalid and reads as the identity
    prim = stage.GetPrimAtPath('/World/EKRAR')
    if not prim.IsValid():
        raise RuntimeError(f'{path}: no stand body /World/EKRAR')
    body = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T  # column vectors
    rotation = Rotation.from_euler('xyz', stand['rotation_deg'], degrees=True).as_matrix()
    return rotation@body[:3, :3], rotation@body[:3, 3]+np.asarray(stand['position_m'], float)


def load_cloths(definition, *, settled=SETTLED, friction=1., coarse_vertices=COARSE_VERTICES, cfg_override=None, **solver):
    from humanoid_newton.runtime.project_catalog import asset_metadata
    ekrar_scene, _ = _package()
    instances = {i['name']: i for i in definition['instances']}
    stand, hamper = instances[STAND], instances[HAMPER]
    rotation, translation = stand_frame(stand)
    scene = ekrar_scene.EkrarScene()
    garments = scene.make_garments(cfg_override or None)  # package physics_config values the run overrides
    with np.load(settled) as data:
        fine = np.asarray(data['positions'], float)
    if len(fine) != sum(len(g.v) for g in garments):
        raise ValueError('Settled garment state does not match the package garments')
    coarse, start, offset = [], [], 0
    for g in garments:
        c = garment_coarse.build(g.v, g.f, g.pins, coarse_vertices)
        coarse.append(c)
        start.append(c.coarse(fine[offset:offset+len(g.v)])@rotation.T+translation)
        offset += len(g.v)
    if coarse_vertices > COARSE_VERTICES and solver.get('untangle_stand', ClothSet.untangle_stand):
        # A finer mesh closes GreenLinen's bundle round the stand's front leg, which the package's settled hang runs
        # through: no turn within swing_off_stand's range clears it (900 and 1200 vertices). Start from
        # the COARSE_VERTICES hang (untangled and settled), rebuilt on the package mesh and gathered to this one.
        base = load_cloths(definition, settled=settled, friction=friction, cfg_override=cfg_override, **solver)
        start = [c.coarse(cb.fine(x)) for c, cb, x in zip(coarse, base.coarse, base.start_positions)]
        solver = dict(solver, untangle_stand=False)
        print(f'Cloth: {coarse_vertices}-vertex garments start from the {COARSE_VERTICES}-vertex hang', flush=True)
    measured = asset_metadata(GARMENT_ASSET).get('garment_measurements', {}).get('garments', {})
    solver.setdefault('garment_mass_kg', {name: float(m['mass_kg']) for name, m in measured.items() if 'mass_kg' in m})
    size = np.asarray(asset_metadata(HAMPER_ASSET)['physics']['nominal_outer_size_m'], float)
    bag = {'centre': np.asarray(hamper['position_m'], float), 'yaw_deg': float(hamper['rotation_deg'][2]),
           'half': size/2}
    hooks = [{'start': np.asarray(h['start'])@rotation.T+translation, 'end': np.asarray(h['end'])@rotation.T+translation,
              'radius_m': h['radius_m']} for h in scene.hooks]  # in garment order (make_garments)
    if solver.get('hook_mode') == 'loop':  # loops on the coarse start hang (before its re-hang below)
        cloth_r = float(solver.get('particle_radius_m') or garments[0].cfg['particle_radius_m'])
        loops = []
        for k, (c, hook) in enumerate(zip(coarse, hooks)):
            points, faces = hook_loop(start[k], c.pins, hook, cloth_r)
            loops.append({'points': points, 'faces': faces, 'n': len(start[k])})
            start[k] = np.vstack([start[k], points])
        solver = dict(solver, loops=loops)
    if solver.get('fill'):  # the filling after each garment's skin (and loop), on the coarse start hang
        spacing = float(solver.get('fill_spacing_m', ClothSet.fill_spacing_m))
        fills = []
        for k, (g, c) in enumerate(zip(garments, coarse)):
            n_skin, n = len(c.coarse(g.v)), len(start[k])
            points, tets = garment_fill(start[k][:n_skin], c.faces, spacing)
            tets = np.where(tets < n_skin, tets, tets-n_skin+n)
            start[k] = np.vstack([start[k], points])
            fills.append({'points': points, 'tets': tets, 'n': n, 'rest': start[k].copy()})
            print(f'Cloth fill: {g.name} {len(points)} interior points, {len(tets)} tetrahedra', flush=True)
        solver = dict(solver, fills=fills)
    solver.pop('particle_radius_m', None)
    cloths = ClothSet(garments, coarse, rotation, translation, np.asarray(scene.vertices, float)@rotation.T+translation,
                      np.asarray(scene.faces, np.int32), start, bag, garments[0].cfg, float(friction),
                      coarse_vertices, hooks=hooks, **solver)
    robot = definition.get('robot_initial_pose')
    if robot is not None and cloths.drape_view is None:  # the robot's start view, about its head cameras' height
        cloths.drape_view = np.asarray(robot['position'], float)+[0., 0., DRAPE_VIEW_ABOVE_PELVIS_M]
    settle_hang(cloths)
    return cloths


def hook_loop(x, pins, hook, cloth_r, spacing=.005, wrap_deg=200.):
    """A cloth loop over a hook branch, sewn to a hung garment's top vertices. The package hangs
    the garments by three pinned top vertices 2-4 cm below the 6.3 mm branch; neither its fine mesh nor the coarse one
    goes over the branch, so contact alone does not hold them; a strip draped over the branch with one end on the
    garment slid off within the 5 s re-hang (the garment outweighs the free end). The loop is the back of
    a shirt collar resting on the hook (the hook goes into the collar, nothing under the branch):
    a band at the branch radius plus the cloth contact radius over the top of the branch, `wrap_deg` round it, both
    ends zipped to the top vertices, `spacing` between vertices over the stretch of the branch they span; lifting
    it takes it off. Returns (points, faces):
    faces index the garment's vertices (< len(x)) and the loop's (len(x)+ ...)."""
    a, b = np.asarray(hook['start'], float), np.asarray(hook['end'], float)
    length = np.linalg.norm(b-a)
    u = (b-a)/length
    up = np.array([0., 0., 1.])-u[2]*u
    up /= np.linalg.norm(up)
    side = np.cross(u, up)
    p = np.asarray(x, float)[pins]
    s = (p-a)@u
    sigma = -1. if ((p-a-np.outer(s, u))@side).mean() < 0 else 1.  # the side the garment hangs on
    s0, s1 = np.clip([s.min(), s.max()], .1*length, .85*length)
    if s1-s0 < 3*spacing:
        s0, s1 = np.clip([(s0+s1)/2-1.5*spacing, (s0+s1)/2+1.5*spacing], .05*length, .9*length)
    cols = np.linspace(s0, s1, max(int(round((s1-s0)/spacing))+1, 4))
    radius = float(hook['radius_m'])+cloth_r+.0015
    n_arc = max(int(round(radius*np.radians(wrap_deg)/spacing)), 6)
    phis = np.linspace(-np.radians(wrap_deg/2), np.radians(wrap_deg/2), n_arc+1)  # 0: top of the branch
    path = [radius*(np.cos(f)*up+np.sin(f)*side) for f in phis]
    points = np.array([a+c_*u+q for c_ in cols for q in path])
    n, n_path = len(x), len(path)
    v = lambda i, j: n+i*n_path+j
    faces = []
    for i in range(len(cols)-1):
        for j in range(n_path-1):
            faces += [(v(i, j), v(i+1, j), v(i+1, j+1)), (v(i, j), v(i+1, j+1), v(i, j+1))]
    B = [int(q) for q in np.asarray(pins)[np.argsort(s)]]  # the top vertices, along the branch
    world = lambda k: points[k-n] if k >= n else p[list(pins).index(k)]
    for end in (0, n_path-1):  # both ends of the collar zipped to the top vertices: the shorter diagonal first
        A = [v(i, end) for i in range(len(cols))]
        i = j = 0
        while i < len(A)-1 or j < len(B)-1:
            if j == len(B)-1 or (i < len(A)-1 and np.linalg.norm(world(A[i+1])-world(B[j]))
                                  <= np.linalg.norm(world(A[i])-world(B[j+1]))):
                faces.append((A[i], B[j], A[i+1]) if end == 0 else (A[i+1], B[j], A[i]))
                i += 1
            else:
                faces.append((A[i], B[j], B[j+1]) if end == 0 else (B[j+1], B[j], A[i]))
                j += 1
    return points, np.array(faces, np.int32)


def display_ranges(cloths):
    """Per garment the particle range its display binds to (global): the garment's own coarse vertices, without
    its hook loop (hook_mode 'loop' appends the loop after them; it is never shown) or its filling."""
    return [(s, s+(cloths.loops[k]['n'] if cloths.loops else cloths.fills[k]['n'] if cloths.fills else e-s))
            for k, (s, e) in enumerate(cloths.ranges)]


def _winding(points, tris):
    """Generalised winding number of each point w.r.t. triangles (n, 3, 3): about 1 inside a closed surface."""
    out = np.zeros(len(points))
    for i in range(0, len(points), 512):
        d = tris[None]-points[i:i+512, None, None]
        a, b, c = d[:, :, 0], d[:, :, 1], d[:, :, 2]
        la, lb, lc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
        num = np.einsum('ijk,ijk->ij', a, np.cross(b, c))
        den = la*lb*lc+np.einsum('ijk,ijk->ij', a, b)*lc+np.einsum('ijk,ijk->ij', b, c)*la+np.einsum('ijk,ijk->ij', c, a)*lb
        out[i:i+512] = 2*np.arctan2(num, den).sum(1)/(4*np.pi)
    return out


def garment_fill(x, faces, spacing=.035, gap=.5, quality=.05):
    """The inside of a garment's skin as tetrahedra. The skin is a tube (open at the neck and the hem); with both
    openings capped it is the closed outside of the scanned bundle. Interior points on a `spacing` lattice inside
    it, at least gap*spacing from the skin's vertices, and Delaunay tetrahedra of skin and interior points whose
    centres lie inside, without slivers (6*sqrt(2)*volume/longest edge^3 below `quality`; 1 is a regular tet).
    Returns (interior points, tets): tets index x (< len(x)) and then the interior points."""
    from scipy.spatial import Delaunay, cKDTree
    x = np.asarray(x, float)
    directed = {(int(a), int(b)) for f in faces for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
    boundary = [(a, b) for a, b in directed if (b, a) not in directed]
    nxt = dict(boundary)
    caps, seen, centres = [], set(), []
    for a0, _ in boundary:  # each opening: a fan from its centre, wound against the skin
        if a0 in seen:
            continue
        loop, a = [], a0
        while a not in seen:
            seen.add(a)
            loop.append(a)
            a = nxt[a]
        centres.append(x[loop].mean(0))
        caps += [(nxt[v], v, len(x)+len(centres)-1) for v in loop]
    closed = np.vstack([x, centres])
    tris = closed[np.vstack([faces, np.array(caps, int).reshape(-1, 3)])]
    lo, hi = x.min(0), x.max(0)
    axes = [np.arange(l+spacing/2, h, spacing) for l, h in zip(lo, hi)]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    grid = grid[cKDTree(x).query(grid)[0] >= gap*spacing]
    interior = grid[np.abs(_winding(grid, tris)) > .5]
    points = np.vstack([x, interior])
    tets = Delaunay(points).simplices
    p = points[tets]
    inside = np.abs(_winding(p.mean(1), tris)) > .5
    volume = np.einsum('ij,ij->i', p[:, 1]-p[:, 0], np.cross(p[:, 2]-p[:, 0], p[:, 3]-p[:, 0]))/6
    longest = np.max([np.linalg.norm(p[:, i]-p[:, j], axis=1) for i in range(4) for j in range(i+1, 4)], axis=0)
    keep = inside & (6*np.sqrt(2)*np.abs(volume)/longest**3 > quality)
    tets, volume = tets[keep], volume[keep]
    tets[volume < 0] = tets[volume < 0][:, [0, 1, 3, 2]]
    used = np.unique(tets[tets >= len(x)])  # interior points left in no tetrahedron
    remap = np.full(len(points), -1)
    remap[:len(x)] = np.arange(len(x))
    remap[used] = len(x)+np.arange(len(used))
    return points[used], remap[tets]


def _add_fill(builder, cloths, fill, g_start, mass):
    """garment_fill's interior particles and Neo-Hookean tetrahedra on one garment (rest = the start hang the fill was
    built on); fill_mass_fraction of the garment's mass moves from the skin into the filling by lumped volume."""
    cfg = cloths.cfg
    E, nu = float(cloths.fill_young_pa), float(cloths.fill_poisson)
    mu, lam = E/(2*(1+nu)), E*nu/((1+nu)*(1-2*nu))
    rest, tets, n = np.asarray(fill['rest'], float), np.asarray(fill['tets']), fill['n']
    p = rest[tets]
    volume = np.einsum('ij,ij->i', p[:, 1]-p[:, 0], np.cross(p[:, 2]-p[:, 0], p[:, 3]-p[:, 0]))/6
    lumped = np.zeros(len(rest))
    np.add.at(lumped, tets, np.repeat(volume[:, None]/4, 4, 1))
    share = cloths.fill_mass_fraction*mass*lumped/volume.sum()
    for i in range(n):
        builder.particle_mass[g_start+i] = builder.particle_mass[g_start+i]*(1-cloths.fill_mass_fraction)+share[i]
    for i in range(n, len(rest)):
        builder.add_particle(wp.vec3(*map(float, rest[i])), wp.vec3(), float(max(share[i], 1e-5)),
                             radius=float(cfg['particle_radius_m']))
    for i in range(len(rest)):
        builder.particle_q[g_start+i] = wp.vec3(*map(float, rest[i]))
    for t in tets:
        builder.add_tetrahedron(*(g_start+int(i) for i in t), k_mu=mu, k_lambda=lam, k_damp=float(cloths.fill_damp))


def near_hooks(cloths, points, distance):
    """Points within `distance` of a garment's hook axis."""
    near = np.zeros(len(points), bool)
    for hook in cloths.hooks:
        a, b = hook['start'], hook['end']
        u = np.clip((points-a)@(b-a)/((b-a)@(b-a)), 0, 1)
        near |= np.linalg.norm(points-(a+u[:, None]*(b-a)), axis=1) < distance
    return near


def stand_capsules(cloths):
    """The stand's tube capsules (eai_stand_capsules.py fit to the package mesh) in the world, (a, b, radius), without
    the garments' own hook branches."""
    out = []
    for c in json.loads(STAND_CAPSULES.read_text())['capsules']:
        a, b = (np.asarray(c[k], float)@cloths.rotation.T+cloths.translation for k in ('a', 'b'))
        if not near_hooks(cloths, ((a+b)/2)[None], .03)[0]:
            out.append((a, b, float(c['radius'])))
    return out


@wp.kernel
def _segment_hits(mesh: wp.uint64, a: wp.array[wp.vec3], b: wp.array[wp.vec3], face: wp.array[wp.int32],
                  at: wp.array[wp.vec3]):
    """First triangle of `mesh` each segment a-b crosses (-1: none) and where."""
    i = wp.tid()
    d = b[i]-a[i]
    length = wp.length(d)
    face[i] = -1
    if length > 1.e-6:
        q = wp.mesh_query_ray(mesh, a[i], d/length, length)
        if q.result:
            face[i] = q.face
            at[i] = a[i]+d/length*q.t


DISPLAY_TUBE_MIN_OPACITY = .3  # splats that decide a display chunk's shift off the tubes (display_part_shift)
DISPLAY_SHIFT_ROUNDS = 6  # display_part_shift repeated on the shifted parts: a shift can move another splat of the part in
DISPLAY_PROP_CYCLES = 2  # the display parts' bag-wall push, then the tube shift again and the wall again (LiveGarmentSplats)
DISPLAY_SHIFT_MIN_M = 1e-6  # a smaller push does not shift a part (the smooth push is never exactly 0 near a tube)


def display_tubes(rotation, translation, hamper=None):
    """The stand tubes the garment display keeps out of: every tube capsule, the garments' hooks included. World (a, b, radius) arrays at stand_frame (rotation,
    translation); with `hamper` (display_hamper) also the hamper's wire frames (up to 17 opaque splats of
    the garment draped over the bag in them)."""
    hooks = [{'start': np.asarray(h['start'])@rotation.T+translation, 'end': np.asarray(h['end'])@rotation.T+translation}
             for h in _package()[0].EkrarScene().hooks]
    tubes = stand_capsules(type('Frame', (), dict(rotation=rotation, translation=translation, hooks=hooks))())
    # and the hooks' own capsules (the fold binding clears them only while the garment hangs; BlackLinen
    # pulled off showed 38-64 opaque splats in its hook)
    caps = json.loads(STAND_CAPSULES.read_text())['capsules']
    for c in caps:
        a, b = (np.asarray(c[k], float)@rotation.T+translation for k in ('a', 'b'))
        if near_hooks(type('Frame', (), dict(hooks=[dict(h, radius_m=0.) for h in hooks]))(), ((a+b)/2)[None], .03)[0]:
            tubes.append((a, b, float(c['radius'])))
    out = (np.array([t[0] for t in tubes]), np.array([t[1] for t in tubes]), np.array([t[2] for t in tubes]))
    if hamper is None:
        return out
    return tuple(np.concatenate([o, h]) for o, h in zip(out, hamper['tubes']))


def display_tube_push(points, tubes, cov=None, sigma=None, rounds=2):
    """Per splat centre (world) its push out of the tubes: the package's hook display correction
    (fold_binding.FoldBinding.deform: radially to the tube radius + 1.5 mm + min(0.75 sigma, 4 mm), smooth, only within
    2-3 cm of the axis), tube after tube, `rounds` times (a splat pushed out of one tube near a junction may land in
    the next). sigma: the splat's extent along the push, from `cov`, or a given per-splat `sigma`."""
    start = np.array(points, float)
    points = start.copy()
    for _ in range(rounds):
        for a, b, radius in zip(*tubes):
            axis = b-a
            length = np.linalg.norm(axis)
            axis = axis/length
            along = np.clip((points-a)@axis, 0, length)
            relative = points-(a+along[:, None]*axis)
            distance = np.linalg.norm(relative, axis=1)
            near = distance < radius+.021
            if not near.any():
                continue
            normal = relative[near]/np.maximum(distance[near, None], 1e-12)
            s = (np.sqrt(np.maximum(np.einsum('ni,nij,nj->n', normal, cov[near], normal), 1e-12)) if cov is not None
                 else sigma[near])
            gap = radius+.0015+np.minimum(.75*s, .004)-distance[near]
            push = .5*(gap+np.sqrt(gap*gap+.0003**2))*np.clip((radius+.021-distance[near])/.01, 0, 1)
            points[near] += normal*push[:, None]
    return points-start


DISPLAY_COLUMN_CLEAR_M = .0055  # display_tube_column: a pressed splat stops this far outside the tube (the push's 1.5 mm
                                # plus its 4 mm cap on 0.75 sigma)
DISPLAY_COLUMN_STEPS, DISPLAY_COLUMN_BISECT = 32, 10  # samples along each splat's column, then bisection steps


def display_tube_column(points, foot, tubes):
    """Garment splat centres (world) pressed against the stand's tubes from the cloth: each splat's column, from its
    foot on the simulated cloth (its binding triangle's point) to the splat, stops where it first comes within a tube's
    radius + DISPLAY_COLUMN_CLEAR_M, and the splat moves there. The scanned bundle lies 2-5.5 cm outside the physics
    skin where it meets the front leg, so with the skin beside a tube the bundle's outer splats wrapped round it (285 deg
    round the front leg, the skin 151 deg; the ring at z 0.84 m through a sheet of splats; GreenLinen
    in the stand leg from the first frame); display_tube_push moved them radially, i.e. onto the tube's far side. Pressed
    along the column, the bundle's outer layers flatten against the tube on the cloth's side, as a leg pressing into a
    gathered garment does. Columns whose foot is inside the tube itself are left to display_tube_push.
    `tubes`: display_tubes arrays. Sampled DISPLAY_COLUMN_STEPS times, then DISPLAY_COLUMN_BISECT bisection steps (the
    GPU display, garment_splats_gpu.k_tube_column, does the same)."""
    points, foot = np.asarray(points, float), np.asarray(foot, float)
    out = points.copy()
    ta, tb, tr = tubes
    grown = np.asarray(tr, float)+DISPLAY_COLUMN_CLEAR_M

    def inside(x, j, radius=None):
        axis = tb[j]-ta[j]
        u = np.clip((x-ta[j])@axis/(axis@axis), 0, 1)
        return np.linalg.norm(x-(ta[j]+u[..., None]*axis), axis=-1) < (grown[j] if radius is None else radius)
    for j in range(len(tr)):
        axis = tb[j]-ta[j]
        u = np.clip((points-ta[j])@axis/(axis@axis), 0, 1)
        near = np.linalg.norm(points-(ta[j]+u[:, None]*axis), axis=1) < grown[j]+np.linalg.norm(points-foot, axis=1)
        near &= ~inside(foot, j, tr[j])  # a foot on the tube (cloth in contact) presses its splats onto the cloth
        rows = np.flatnonzero(near)
        if not len(rows):
            continue
        f, d = foot[rows], out[rows]-foot[rows]
        s = np.arange(1, DISPLAY_COLUMN_STEPS+1)/DISPLAY_COLUMN_STEPS
        hit = inside(f[:, None]+s[None, :, None]*d[:, None], j)  # (rows, steps)
        first = np.where(hit.any(1), hit.argmax(1), -1)
        keep = first >= 0
        rows, f, d, first = rows[keep], f[keep], d[keep], first[keep]
        lo, hi = first/DISPLAY_COLUMN_STEPS, (first+1)/DISPLAY_COLUMN_STEPS
        for _ in range(DISPLAY_COLUMN_BISECT):
            mid = (lo+hi)/2
            m = inside(f+mid[:, None]*d, j)
            hi, lo = np.where(m, mid, hi), np.where(m, lo, mid)
        out[rows] = f+lo[:, None]*d
    return out


def display_hamper(config):
    """The hamper parts the garment display keeps out of, at the hamper's layout pose in `config` (the run's scene; a
    valid run leaves the hamper where it stands): its wire frames (hamper_frame: world (a, b, radius) arrays) and its
    bag wall (bag_walls' fitted outline: angles ascending with the first repeated + 2 pi, radii per level and angle,
    levels, centre, yaw in radians, the wall boxes' top level and thickness). None without a hamper."""
    import json
    from humanoid_newton.runtime.project_catalog import asset_file
    hamper = next((i for i in config['instances'] if i['name'] == HAMPER), None)
    if hamper is None:
        return None
    bag = {'centre': np.asarray(hamper['position_m'], float), 'yaw_deg': float(hamper['rotation_deg'][2])}
    frame = hamper_frame(bag)
    fit = json.loads((asset_file(HAMPER_ASSET, 'newton_usd').parent/'collision_fit.json').read_text())
    angles, levels, radii = (np.asarray(fit[k], float) for k in ('angles', 'z_levels', 'radii'))
    order = np.argsort(angles)
    return dict(tubes=(np.array([f[0] for f in frame]), np.array([f[1] for f in frame]),
                       np.array([f[2] for f in frame])),
                angles=np.r_[angles[order], angles[order][0]+2*np.pi], radii=np.c_[radii[:, order], radii[:, order][:, :1]],
                levels=levels, centre=bag['centre'], yaw=float(np.radians(bag['yaw_deg'])),
                rotation=Rotation.from_euler('z', bag['yaw_deg'], degrees=True).as_matrix(), top=float(levels[-1]+.005),
                wall=float(ClothSet.bag_wall_m))


def prop_move(q_now, q_ref):
    """A prop body's rigid motion from its pose `q_ref` to `q_now` (body_q rows: position, quaternion xyzw) as a world
    (rotation matrix, translation) map."""
    from scipy.spatial.transform import Rotation
    q_now, q_ref = np.asarray(q_now, float), np.asarray(q_ref, float)
    R = (Rotation.from_quat(q_now[3:7])*Rotation.from_quat(q_ref[3:7]).inv()).as_matrix()
    return R, q_now[:3]-R@q_ref[:3]


def prop_moves(labels, body_q, body_q_ref):
    """(stand, hamper) prop_move maps from the body poses `body_q_ref` to `body_q` (rows by body `labels`); the
    identity for a prop the scene lacks."""
    out = []
    for name in (STAND, HAMPER):
        ids = [i for i, label in enumerate(labels) if f'/objects/{name}/' in label+'/']
        out.append(prop_move(body_q[ids[0]], body_q_ref[ids[0]]) if len(ids) == 1 else (np.eye(3), np.zeros(3)))
    return tuple(out)


def display_props_at(tubes, n_stand, hamper, stand_move, hamper_move):
    """display_tubes / display_hamper geometry after the props' rigid motion (prop_move maps): the garment display's
    corrections follow the visible stand and hamper (they stayed at the layout poses while the robot
    pushed the hamper up to 11.6 cm and the stand 3.8 cm). `tubes`: display_tubes
    arrays, the first `n_stand` the stand's and its hooks', the rest the hamper's frames. The bag outline takes the
    hamper's whole rotation (`rotation`, bag frame -> world): leaned on, it tipped 3-4 deg, 3-4 cm at the garment's
    height. Returns (tubes, hamper)."""
    (Rs, ts), (Rh, th) = stand_move, hamper_move
    moved = tuple(np.r_[e[:n_stand]@Rs.T+ts, e[n_stand:]@Rh.T+th] for e in tubes[:2])+(tubes[2],)
    if hamper is None:
        return moved, None
    frames = tuple(e@Rh.T+th for e in hamper['tubes'][:2])+(hamper['tubes'][2],)
    return moved, dict(hamper, tubes=frames, centre=Rh@hamper['centre']+th, rotation=Rh@hamper['rotation'],
                       yaw=float(hamper['yaw']+np.arctan2(Rh[1, 0], Rh[0, 0])))


def bag_offset(points, bag):
    """Hamper-frame coordinates of world `points` and their radial offset (m) from the bag outline (display_hamper)."""
    local = (np.asarray(points, float)-bag['centre'])@np.asarray(bag['rotation'], float)  # bag frame
    a, r, levels = bag['angles'], bag['radii'], bag['levels']
    theta = np.mod(np.arctan2(local[..., 1], local[..., 0])-a[0], 2*np.pi)+a[0]
    k = np.clip(np.searchsorted(a, theta, 'right')-1, 0, len(a)-2)
    wa = (theta-a[k])/(a[k+1]-a[k])
    z = np.clip(local[..., 2], levels[0], levels[-1])
    m = np.clip(np.searchsorted(levels, z, 'right')-1, 0, len(levels)-2)
    wz = (z-levels[m])/(levels[m+1]-levels[m])
    r0, r1 = r[m, k]*(1-wa)+r[m, k+1]*wa, r[m+1, k]*(1-wa)+r[m+1, k+1]*wa
    return local, np.hypot(local[..., 0], local[..., 1])-(r0*(1-wz)+r1*wz)


def display_bag_column(points, foot, bag):
    """Garment splat centres (world) pressed against the hamper's bag wall from the cloth (display_tube_column's rule
    for the bag): a column from a foot inside the outline or beyond the wall's outer face, below the wall's top, stops
    where it first comes within DISPLAY_COLUMN_CLEAR_M of the wall. A garment lying in the bag against its wall put its bundle's outer splats into and through the wall
    (up to 196 opaque splats in the 1 cm wall)."""
    points, foot = np.asarray(points, float), np.asarray(foot, float)
    clear, wall, top, low = DISPLAY_COLUMN_CLEAR_M, bag['wall'], bag['top'], bag['levels'][0]

    def in_wall(x):
        local, d = bag_offset(x, bag)
        return (d > -clear) & (d < wall+clear) & (local[..., 2] >= low) & (local[..., 2] <= top)
    out = points.copy()
    lf, df = bag_offset(foot, bag)
    lp, dp = bag_offset(points, bag)
    # feet in the bag or beyond its wall (a foot on the wall, cloth in contact, presses its splats onto the cloth)
    rows = np.flatnonzero((lf[:, 2] <= top) & (lf[:, 2] >= low)
                          & (((df < 0) & (dp > -clear)) | ((df > wall) & (dp < wall+clear))))
    if not len(rows):
        return out
    f, d = foot[rows], points[rows]-foot[rows]
    s = np.arange(1, DISPLAY_COLUMN_STEPS+1)/DISPLAY_COLUMN_STEPS
    hit = in_wall(f[:, None]+s[None, :, None]*d[:, None])
    first = np.where(hit.any(1), hit.argmax(1), -1)
    keep = first >= 0
    rows, f, d, first = rows[keep], f[keep], d[keep], first[keep]
    lo, hi = first/DISPLAY_COLUMN_STEPS, (first+1)/DISPLAY_COLUMN_STEPS
    for _ in range(DISPLAY_COLUMN_BISECT):
        mid = (lo+hi)/2
        m = in_wall(f+mid[:, None]*d)
        hi, lo = np.where(m, mid, hi), np.where(m, lo, mid)
    out[rows] = f+lo[:, None]*d
    return out


def display_bag_side(points, foot, bag):
    """Garment splat centres (world) kept on their cloth's side of the hamper's bag wall: a splat below the wall's top
    whose foot on the simulated cloth (its binding triangle's point) lies outside the fitted outline but which itself
    lies inside it or within DISPLAY_COLUMN_CLEAR_M of it moves radially (hamper frame) to that clearance outside, and
    one whose foot is inside moves to the clearance inside (a foot above the top: only if its column meets the outline
    below the top, else the fabric is draped over the rim). The package's hang shows GreenLinen's scanned bundle 2 cm
    into the bag while its cloth hangs outside it (first frame: 185 opaque splats inside the
    bag, the cloth 0.9-18 cm outside); the splats move at most that far, the hang keeps its
    shape."""
    points, foot = np.asarray(points, float), np.asarray(foot, float)
    clear, top, low = DISPLAY_COLUMN_CLEAR_M, bag['top'], bag['levels'][0]
    lf, df = bag_offset(foot, bag)
    lp, dp = bag_offset(points, bag)
    below = (lp[:, 2] <= top) & (lp[:, 2] >= low) & (lf[:, 2] >= low)  # a foot may lie above the top (over the rim)
    target = np.where(df >= 0, clear, -clear)  # a foot in the collider's outer padding is outside the visible wall
    wrong = below & np.where(df >= 0, dp < clear, dp > -clear)
    over = wrong & (lf[:, 2] > top)  # a foot above the top: wrong only if its column meets the outline below the top
    if over.any():
        f, d = foot[over], points[over]-foot[over]
        lo, hi = np.zeros(len(f)), np.ones(len(f))
        side = df[over] >= 0
        for _ in range(12):
            mid = (lo+hi)/2
            m = (bag_offset(f+mid[:, None]*d, bag)[1] >= 0) == side
            lo, hi = np.where(m, mid, lo), np.where(m, hi, mid)
        crossing = bag_offset(f+((lo+hi)/2)[:, None]*d, bag)[0][:, 2]
        wrong[np.flatnonzero(over)[crossing > top]] = False  # draped over the rim
    out = points.copy()
    if not wrong.any():
        return out
    radial = lp[wrong, :2]/np.maximum(np.linalg.norm(lp[wrong, :2], axis=1, keepdims=True), 1e-9)
    move = radial*(target[wrong]-dp[wrong])[:, None]  # hamper frame, horizontal
    out[wrong] += np.c_[move, np.zeros(len(move))]@np.asarray(bag['rotation'], float).T
    return out


def display_part_bag(points, part, n_parts, ref, bag):
    """Translation per display part that keeps its opaque splats on its cloth's side of the bag wall (display_bag_side
    for the parts, as display_part_shift for the tubes): `points` the parts' opaque splats placed by their transforms,
    `part` each one's part, `ref` per part its chunk's coarse vertex. A splat below the wall's top on the other side
    of the fitted outline than its part's vertex (or within DISPLAY_COLUMN_CLEAR_M of it) asks for the radial move to
    that clearance; each part takes its largest. Parts whose vertex lies above the top (fabric over the rim) stay.
    The parts are rigid or affine fits of their splats, so a garment lying in the bag still showed 17-82 opaque splats
    up to 1 cm beyond its wall after the per-splat side."""
    points, ref = np.asarray(points, float), np.asarray(ref, float)
    clear, top, low = DISPLAY_COLUMN_CLEAR_M, bag['top'], bag['levels'][0]
    lr, dr = bag_offset(ref, bag)
    lp, dp = bag_offset(points, bag)
    dref, zref = dr[part], lr[part, 2]
    outside = dref >= bag['wall']  # a vertex within the wall band is cloth pressed on the inner surface: inside
    target = np.where(outside, clear, -clear)
    wrong = (lp[:, 2] <= top) & (lp[:, 2] >= low) & (zref <= top) & (zref >= low) \
        & np.where(outside, dp < clear, dp > -clear)
    shift = np.zeros((n_parts, 3))
    if not wrong.any():
        return shift
    radial = lp[wrong, :2]/np.maximum(np.linalg.norm(lp[wrong, :2], axis=1, keepdims=True), 1e-9)
    move = radial*(target[wrong]-dp[wrong])[:, None]
    push = np.c_[move, np.zeros(len(move))]@np.asarray(bag['rotation'], float).T
    rows = np.flatnonzero(wrong)
    order = np.argsort(np.einsum('ni,ni->n', push, push))  # ascending: each part's largest move is written last
    shift[part[rows[order]]] = push[order]
    return shift


DISPLAY_HAND_CLEAR_M = .003  # display_part_hands: a splat leaves a hand hull to this far outside it (the dent's clearance)
DISPLAY_HAND_ROUNDS = 4


def display_part_hands(points, part, n_parts, hulls, clearance=DISPLAY_HAND_CLEAR_M):
    """Translation per display part that takes its opaque splats out of the hands' collision hulls (as display_part_shift
    for the tubes): a splat inside a hull (grown by `clearance`) asks for the move out through the hull's shallowest
    face; each part takes its largest. `hulls`: HandHulls.world entries (planes n.x + b <= 0 inside, centre, radius) of
    both hands. The hand dent presses cells towards the cloth's plane, which a pinching hand passes through: the left
    hand's fingers still showed inside BlackLinen with it (6-91 opaque splats in
    its hulls, up to 15.9 mm)."""
    points = np.asarray(points, float)
    push = np.zeros_like(points)
    size = np.zeros(len(points))
    for pl, centre, radius in hulls:
        near = np.flatnonzero(np.linalg.norm(points-centre, axis=1) < radius+clearance)
        if not len(near):
            continue
        d = points[near]@pl[:, :3].T+pl[:, 3]
        j = d.argmax(1)
        depth = clearance-d[np.arange(len(near)), j]
        inside = depth > 0
        rows, move = near[inside], pl[j[inside], :3]*depth[inside, None]
        bigger = np.einsum('ni,ni->n', move, move) > size[rows]
        push[rows[bigger]], size[rows[bigger]] = move[bigger], np.einsum('ni,ni->n', move, move)[bigger]
    shift = np.zeros((n_parts, 3))
    hit = np.flatnonzero(size > 0)
    if len(hit):
        order = hit[np.argsort(size[hit])]
        shift[part[order]] = push[order]
    return shift


DISPLAY_SHRINK_SCALES = (.8, .6, .45, .3, .2, .1)  # display_part_shrink's trial scales about the part's cloth foot
DISPLAY_SHRINK_TEST_M = DISPLAY_HAND_CLEAR_M-1e-4  # display_part_shrink's inside test: short of the push's target, so a
                                                   # splat display_part_hands just put on it is out (at the target the
                                                   # GPU and the CPU split on 1e-15, 25 prims apart)


def inside_hulls(points, hulls, clearance=DISPLAY_HAND_CLEAR_M):
    """Per point: inside any of `hulls` (HandHulls.world entries) grown by `clearance`."""
    points = np.asarray(points, float)
    out = np.zeros(len(points), bool)
    for pl, centre, radius in hulls:
        near = np.flatnonzero(np.linalg.norm(points-centre, axis=1) < radius+clearance)
        if len(near):
            out[near[(points[near]@pl[:, :3].T+pl[:, 3]).max(1) < clearance]] = True
    return out


def inside_tubes(points, tubes):
    """Per point: inside any of `tubes` (display_tubes arrays)."""
    points = np.asarray(points, float)
    out = np.zeros(len(points), bool)
    for a, b, r in zip(*tubes):
        w = np.clip((points-a)@(b-a)/((b-a)@(b-a)), 0, 1)
        out |= np.linalg.norm(points-(a+w[:, None]*(b-a)), axis=1) < r
    return out


def display_part_shrink(points, part, foot, hulls, tubes=None):
    """Scale per display part (about its foot on the simulated cloth, `foot` per part) for the parts the pushes could
    not take out of the robot's hulls or the tubes (`tubes`: display_tubes arrays): the largest of
    DISPLAY_SHRINK_SCALES at which none of its opaque splats is inside a hull or a tube (else the least). A part
    wrapped round a finger can only move into the next one (a grasped GreenLinen kept 7-118 opaque splats in the right
    hand's hulls); between a stand leg and the hamper pushed against it the tube
    shift and the wall's push undid each other (up to 17 opaque GreenLinen splats 3 mm in). The cloth
    itself lies outside, so the part shrinks onto it, as fabric squeezed under the fingers (a foot the coarse cloth
    put a little into a hull is first moved out of it as display_part_hands moves a splat). Returns {part: (scale,
    foot)}."""
    points = np.asarray(points, float)

    def inside(p):
        out = inside_hulls(p, hulls, DISPLAY_SHRINK_TEST_M) if hulls else np.zeros(len(p), bool)
        return out | inside_tubes(p, tubes) if tubes is not None else out
    out = {}
    for k in np.unique(part[inside(points)]):
        rows = np.flatnonzero(part == k)
        f = np.asarray(foot[k], float)
        if hulls:  # a foot in a hull first leaves it, unless into a tube: a hand holding the cloth against the
            # stand (the hull is larger than the visible hand, the tube is the stand)
            moved = f+display_part_hands(f[None], np.zeros(1, int), 1, hulls)[0]
            f = f if tubes is not None and inside_tubes(moved[None], tubes)[0] else moved
        for scale in DISPLAY_SHRINK_SCALES:
            if not inside(f+scale*(points[rows]-f)).any():
                break
        out[int(k)] = (scale, f)
    return out


def display_tube_clearance(points, cov, rotation, translation, hamper=None):
    """Garment splat centres (world) moved out of the stand's tubes (display_tube_push). The scanned garment is a bundle
    round the physics skin (70 % of its opaque splats outside it, 2-5.5 cm where it meets the front leg), so a skin
    clear of a tube still showed the bundle's outer splats inside it (80 opaque GreenLinen splats in the front leg and
    the ring). For the first-frame placement; display_part_shift keeps the chunks clear afterwards."""
    return np.asarray(points, float)+display_tube_push(points, display_tubes(rotation, translation, hamper), cov=cov)


def display_part_shift(points, sigma, part, n_parts, tubes):
    """Translation per display part (a rigid splat chunk or a dent cell) that clears its splats off the tubes: the push
    (display_tube_push) of its splat pushed furthest. The parts are rigid or affine fits of their splats, which spread
    over the bundle's few centimetres, so a push of the bound splats before the fit did not survive it (the v33
    expert's pull-off: 100-190 opaque GreenLinen splats in the front leg either way). `points`: the parts'
    splats placed by their transforms, `part`: each one's part index."""
    push = display_tube_push(points, tubes, sigma=sigma)
    size = np.einsum('ni,ni->n', push, push)
    shift = np.zeros((n_parts, 3))
    hit = np.flatnonzero(size > DISPLAY_SHIFT_MIN_M**2)
    if len(hit):
        order = hit[np.argsort(size[hit])]  # ascending: the largest push of each part is written last
        shift[part[order]] = push[order]
    return shift


def swing_off_stand(cloths, margin=.004, yaw_deg=40., swing_deg=30., step_deg=2., drape=True):
    """Take a threaded garment off the stand's tubes before the settle: turn it rigidly about its hook (yaw about the
    vertical and swing about the branch, both through the branch axis, so the gathered top stays on the hook) by the
    smallest turn after which no tube axis crosses its triangles, none of its vertices is within `margin` of a tube
    surface and none of its edges crosses another garment. The settle then lets it fall back against the tube.
    The package's settled hang has the stand's front leg running through GreenLinen's hollow bundle (in at z 0.96 m,
    out at 1.10 m, 2-3 cm from its centroid): 18 deg of swing clears it. (Pushing the crossed patches apart one by one
    crosses the bundle's other layer, and with self contact within a garment the settle never comes to rest.)
    With `drape` (default: GreenLinen lies over the front leg and covers it) the turn must also
    leave the garment covering the tubes it was threaded on, seen from the robot's start (`cloths.drape_view`, covers);
    the smallest such turn, else the smallest clearing one (with a notice). The smallest clearing turn alone (+6 deg about the hook) puts GreenLinen under the leg: from
    the robot's start view none of the leg inside its outline would be hidden by it."""
    capsules = stand_capsules(cloths)
    ca = np.array([c[0] for c in capsules]); cb = np.array([c[1] for c in capsules])
    radii = np.array([c[2] for c in capsules])
    a, b = wp.array(ca.astype(np.float32), dtype=wp.vec3), wp.array(cb.astype(np.float32), dtype=wp.vec3)
    face, at = wp.zeros(len(ca), dtype=wp.int32), wp.zeros(len(ca), dtype=wp.vec3)

    def tube_clearance(x, skip=()):
        foot = np.clip(((x[:, None]-ca[None])*(cb-ca)[None]).sum(-1)/((cb-ca)**2).sum(-1)[None], 0, 1)
        gap = np.linalg.norm(x[:, None]-(ca[None]+foot[..., None]*(cb-ca)[None]), axis=-1)-radii[None]
        gap[:, list(skip)] = np.inf
        return gap.min()

    def hits(mesh, points, x, p, q):
        points.assign(x.astype(np.float32))
        mesh.refit()
        f = wp.zeros(len(p), dtype=wp.int32)
        wp.launch(_segment_hits, len(p), inputs=[mesh.id, wp.array(p.astype(np.float32), dtype=wp.vec3),
                                                 wp.array(q.astype(np.float32), dtype=wp.vec3), f,
                                                 wp.zeros(len(p), dtype=wp.vec3)])
        return f.numpy() >= 0

    def crossings(mesh, points, x, p, q):
        return int(hits(mesh, points, x, p, q).sum())

    view = getattr(cloths, 'drape_view', None)

    def covers(y, faces, threaded):
        """Does the garment `y` cover the tubes it was threaded on from `view` (drape): of their points inside its
        outline seen from there (a vertex within 2 cm of the sight line), at least DRAPE_COVER hidden behind its cloth."""
        if view is None or not len(threaded):
            return True
        eye = np.asarray(view, float)
        pts = np.concatenate([ca[j][None]+np.linspace(0, 1, 60)[:, None]*(cb[j]-ca[j])[None] for j in threaded])
        d = pts-eye
        unit = d/np.linalg.norm(d, axis=1, keepdims=True)
        inside = np.array([np.linalg.norm(np.cross(y-eye, u_), axis=1).min() < .02 for u_ in unit])
        if not inside.any():
            return True
        m = wp.Mesh(points=wp.array(y.astype(np.float32), dtype=wp.vec3),
                    indices=wp.array(faces.ravel().astype(np.int32), dtype=wp.int32))
        f = wp.zeros(int(inside.sum()), dtype=wp.int32)
        wp.launch(_segment_hits, len(f), inputs=[m.id, wp.array(np.repeat(eye[None], len(f), 0).astype(np.float32),
                                                                  dtype=wp.vec3),
                                                 wp.array((eye+d[inside]*.999).astype(np.float32), dtype=wp.vec3), f,
                                                 wp.zeros(len(f), dtype=wp.vec3)])
        return float((f.numpy() >= 0).mean()) >= DRAPE_COVER

    out = [np.array(x, float) for x in cloths.start_positions]
    turns = sorted(((y, s) for y in np.arange(-yaw_deg, yaw_deg+1e-9, step_deg)
                    for s in np.arange(-swing_deg, swing_deg+1e-9, step_deg)), key=lambda t: np.hypot(*t))
    if drape:  # the drape needs larger turns: the front leg's cover took -40 deg about GreenLinen's hook
        turns = sorted(set(turns) | {(y, s) for y in np.arange(-DRAPE_YAW_DEG, DRAPE_YAW_DEG+1e-9, DRAPE_STEP_DEG)
                                     for s in np.arange(-DRAPE_SWING_DEG, DRAPE_SWING_DEG+1e-9, DRAPE_STEP_DEG)},
                       key=lambda t: np.hypot(*t))
    cloths.draped = False
    for k, (g, c, hook) in enumerate(zip(cloths.garments, cloths.coarse, cloths.hooks)):
        x = out[k]
        points = wp.array(x.astype(np.float32), dtype=wp.vec3)
        mesh = wp.Mesh(points=points, indices=wp.array(c.faces.ravel().astype(np.int32), dtype=wp.int32))
        others = [(out[j], cloths.coarse[j]) for j in range(len(out)) if j != k]
        edges = [np.unique(np.sort(np.vstack([o.faces[:, [0, 1]], o.faces[:, [1, 2]], o.faces[:, [2, 0]]]), 1), axis=0)
                 for _, o in others]
        threaded = np.flatnonzero(hits(mesh, points, x, ca, cb))  # the tubes whose axes cross the garment
        if not len(threaded) and tube_clearance(x) >= margin:
            continue
        h0, h1 = np.asarray(hook['start'], float), np.asarray(hook['end'], float)
        axis = (h1-h0)/np.linalg.norm(h1-h0)
        top = x[c.pins].mean(0)
        pivot = h0+((top-h0)@axis)*axis  # on the branch axis
        clear_turns, draped = [], None
        for yaw, swing in turns:
            turn = Rotation.from_rotvec(np.radians(swing)*axis)*Rotation.from_euler('z', yaw, degrees=True)
            y = turn.apply(x-pivot)+pivot
            if crossings(mesh, points, y, ca, cb):
                continue
            if any(crossings(mesh, points, y, xo[e[:, 0]], xo[e[:, 1]]) for (xo, _), e in zip(others, edges)):
                continue
            if tube_clearance(y) >= margin:
                clear_turns.append((yaw, swing, y))
                if not drape:
                    break
            # draped: resting on the tubes it was threaded on (the settle lets it lie on them), clear of the others
            if drape and draped is None and tube_clearance(y, threaded) >= margin and covers(y, c.faces, threaded):
                draped = (yaw, swing, y)
            if clear_turns and (draped is not None or not drape):
                break
        if drape and draped is not None:
            # the turn fades in over DRAPE_TOP_FADE_M from the pinned top, which stays where it hangs: turned with the
            # body, -40 deg about the branch put it over the branch's top, i.e. off the hook;
            # held still while the body turned, the top's edges kept the settle at 9 cm/s
            yaw_, swing_, _ = draped
            r_ = np.clip(np.linalg.norm(x-top, axis=1)/DRAPE_TOP_FADE_M, 0, 1)
            w_ = r_*r_*(3-2*r_)
            y_ = np.array([(Rotation.from_rotvec(np.radians(swing_*wk)*axis)*Rotation.from_euler('z', yaw_*wk, degrees=True)
                            ).apply(xk-pivot)+pivot for xk, wk in zip(x, w_)])
            clear_turns = [(yaw_, swing_, y_)]
        else:
            if not clear_turns:
                raise RuntimeError(f'{g.name}: no turn within {yaw_deg}/{swing_deg} deg clears the stand tubes')
            if drape and len(threaded):
                print(f'Cloth {g.name}: no turn drapes it over the tubes {threaded.tolist()}; the smallest clearing one',
                      flush=True)
            clear_turns = clear_turns[:1]
        yaw, swing, y = clear_turns[-1]
        out[k] = y
        cloths.draped |= bool(drape and draped is not None)
        how = 'draped over the tubes it was threaded on' if drape and draped is not None else 'to clear the tubes'
        print(f'Cloth {g.name}: threaded on the stand; turned {yaw:+.0f} deg about the vertical and {swing:+.0f} deg '
              f'about its hook, {how}', flush=True)
    cloths.start_positions = out


def settle_hang(cloths, seconds=5., dt=.005):
    """Hang the coarse garments to rest once (pins fixed; stand, hamper bag walls; this solver setting) and start from
    there. The package's settled hang is a fine-mesh equilibrium; mapped to the coarse mesh the garments sagged 5-9 cm
    in the first seconds after waking, i.e. a garment moved by itself when a hand came near."""
    import dataclasses
    import newton
    if cloths.untangle_stand and cloths.stand_capsules:
        swing_off_stand(cloths, drape=bool(getattr(cloths, 'untangle_drape', True)))  # ClothSet.untangle_drape
        # a draped garment swings back onto the tubes from its turn: 8 s left it at 10.8 cm/s, 30 s at 2 cm/s
        seconds = max(seconds, DRAPE_SETTLE_S if getattr(cloths, 'draped', False) else 8.)
    probe = dataclasses.replace(cloths, ranges=[], pins=[], bunch=[], hook_bunch_m=0.)  # the settle: the pins alone
    builder = newton.ModelBuilder()
    add_cloths(builder, probe)
    for i, kind in enumerate(builder.shape_type):  # full-surface contact samples the meshes' SDFs, as in the scene
        if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
            builder.shape_force_sdf[i] = True
    model = builder.finalize(device='cuda:0')
    active = int(newton.ParticleFlags.ACTIVE)
    flags = model.particle_flags.numpy() | active
    for pins in ([] if cloths.loops else probe.pins):  # with hook loops the garments hang on them
        flags[pins-probe.start] &= ~active
    model.particle_flags.assign(flags)
    cfg = cloths.cfg
    model.soft_contact_ke, model.soft_contact_kd = float(cfg['contact_stiffness']), float(cfg['contact_damping'])
    model.soft_contact_mu, model.soft_contact_margin = cloths.friction, .008
    vbd, pipeline = _cloth_vbd(model, probe), _cloth_pipeline(model, probe)
    contacts, control = pipeline.contacts(), model.control()
    a, b = model.state(), model.state()
    # the run's substeps (contacts once per step, as ClothSolver.awake_step): stepped once per 5 ms, the 2 x 6
    # collar hang dropped the black garment off its hook (108 cm)
    n = max(int(cloths.substeps), 1)
    graphs, ends = [], []
    for s_in, s_out in ((a, b), (b, a)):
        with wp.ScopedCapture(device=model.device) as capture:
            pipeline.collide(s_in, contacts)
            src = s_in
            for _ in range(n):
                dst = s_out if src is s_in else s_in
                vbd.step(src, dst, control, contacts, dt/n)
                src = dst
        graphs.append(capture.graph)
        ends.append(0 if src is a else 1)
    now = 0  # the state (a: 0, b: 1) holding the current positions
    for k in range(int(seconds/dt)):
        wp.capture_launch(graphs[now])
        now = ends[now]
    a = (a, b)[now]
    q, v = a.particle_q.numpy().astype(float), a.particle_qd.numpy()
    moved = [float(np.linalg.norm(q[s-probe.start:e-probe.start]-x, axis=1).max())
             for (s, e), x in zip(probe.ranges, cloths.start_positions)]
    cloths.start_positions = [q[s-probe.start:e-probe.start] for s, e in probe.ranges]
    print(f'Cloth hang settled on the coarse mesh in {seconds:.0f} s: largest vertex move '
          f'{", ".join(f"{g.name} {m*100:.1f} cm" for g, m in zip(cloths.garments, moved))}, '
          f'final peak speed {np.linalg.norm(v, axis=1).max()*100:.2f} cm/s', flush=True)


def _materials(builder, cloths, g, c, g_start, edge_start, tri_count):
    """The package's per-element layout (newton_clothes.ClothesSimulation) on the coarse mesh."""
    cfg = cloths.cfg
    local_z = ((c.coarse(g.binding_v)-g.offset)@g.rotation)[:, 2]
    if cfg.get('neckline_membrane_multiplier', 1.) > 1:
        depth = local_z.max()-local_z[c.faces].mean(1)
        for i in np.flatnonzero(depth < .035):
            t = len(builder.tri_materials)-tri_count+int(i)
            ke, ka, kd, drag, lift = builder.tri_materials[t]
            factor = cfg['neckline_membrane_multiplier']
            builder.tri_materials[t] = (ke*factor, ka*factor, kd, drag, lift)
    if cfg.get('top_bending_multiplier', 1.) > 1:
        reference = c.coarse(g.bending_reference)
        for edge_id in range(edge_start, len(builder.edge_indices)):
            edge = np.asarray(builder.edge_indices[edge_id])[-2:]-g_start
            if np.max(np.asarray(builder.edge_indices[edge_id]))-g_start >= len(local_z):  # a hook loop's edge
                continue
            depth = local_z.max()-local_z[edge].mean()
            t = np.clip((depth-.025)/.075, 0, 1)
            weight = 1-t*t*(3-2*t)
            ke, kd = builder.edge_bending_properties[edge_id]
            builder.edge_bending_properties[edge_id] = (ke*(1+(cfg['top_bending_multiplier']-1)*weight), kd*(1+2*weight))
            if cfg.get('top_bending_rest_from_reference') and weight > 0:
                indices = np.asarray(builder.edge_indices[edge_id])-g_start
                if np.all(indices >= 0):
                    x1, x2, x3, x4 = reference[indices]
                    n1 = np.cross(x3-x1, x4-x1); n2 = np.cross(x4-x2, x3-x2)
                    if np.linalg.norm(n1) < 1e-12 or np.linalg.norm(n2) < 1e-12:
                        continue
                    n1 /= np.linalg.norm(n1); n2 /= np.linalg.norm(n2)
                    direction = (x4-x3)/np.linalg.norm(x4-x3)
                    rest = np.arctan2(np.dot(np.cross(n1, n2), direction), np.clip(np.dot(n1, n2), -1, 1))
                    old = builder.edge_rest_angle[edge_id]
                    builder.edge_rest_angle[edge_id] = old+weight*np.angle(np.exp(1j*(rest-old)))


def bag_walls(bag, sectors=16, thickness=.01, overlap=.005, inset=0.):
    """The hamper bag for cloth contact: thin boxes on the package's fitted bag outline (collision_fit.json: median
    wall radius over 48 directions at 7 heights, asset frame, the outline its own wall panels follow), one per
    `sectors` direction and height band with the inner face on the outline, plus the bottom; at the bag's world pose.
    The registered outer size stands 2-3.6 cm outside the walls and 3.6 cm above the
    rim, and the bag narrows to +-0.11 m at the bottom: garments draped over that box showed through the bag.
    Returns [(centre, quat_xyzw, half_extents)]."""
    import json
    from humanoid_newton.runtime.project_catalog import asset_file
    fit = json.loads((asset_file(HAMPER_ASSET, 'newton_usd').parent/'collision_fit.json').read_text())
    angles, levels, radii = (np.asarray(fit[k], float) for k in ('angles', 'z_levels', 'radii'))
    n, step = len(angles), len(angles)//sectors
    corner = lambda i, j: np.r_[radii[j, i % n]*np.cos(angles[i % n]), radii[j, i % n]*np.sin(angles[i % n]), levels[j]]
    pose, centre = Rotation.from_euler('z', bag['yaw_deg'], degrees=True), np.asarray(bag['centre'], float)
    boxes = []
    for j in range(len(levels)-1):
        for i in range(0, n, step):
            c = [corner(i, j), corner(i+step, j), corner(i, j+1), corner(i+step, j+1)]
            along, up = (c[1]+c[3]-c[0]-c[2])/2, (c[2]+c[3]-c[0]-c[1])/2
            e1 = along/np.linalg.norm(along)
            e2 = up-(up@e1)*e1
            e2 /= np.linalg.norm(e2)
            e3 = np.cross(e1, e2)  # outward: the angles run anticlockwise
            local = Rotation.from_matrix(np.column_stack((e1, e2, e3)))
            ins_ = inset if j < len(levels)-2 else 0.  # not the top band: a thicker top held garments on the rim (P1, 11-12)
            mid = np.mean(c, axis=0)+e3*(thickness-ins_)/2  # inner face `inset` inside the outline (bag_wall_inset_m)
            half = (np.linalg.norm(along)/2+overlap, np.linalg.norm(up)/2+overlap, (thickness+ins_)/2)
            boxes.append((centre+pose.apply(mid), (pose*local).as_quat(), half))
    bottom = np.array([corner(i, 0)[:2] for i in range(n)])
    lo, hi = bottom.min(0), bottom.max(0)
    boxes.append((centre+pose.apply(np.r_[(lo+hi)/2, levels[0]-(thickness-inset)/2]), pose.as_quat(),
                  (*((hi-lo)/2), (thickness+inset)/2)))
    return boxes


def bag_rim(bag, radius):
    """The bag's rim for cloth contact: capsules of `radius` along the fitted outline at its top level (the package's
    stiff elastic top band with the bag folded over it). A garment draped across the 1 cm wall had single 2.5 cm edges
    from inside to outside under the rim; round a rim the vertices on its two
    sides lie at least 2*(radius + particle radius) apart, more than an edge. Returns [(a, b, radius)] world."""
    import json
    from humanoid_newton.runtime.project_catalog import asset_file
    fit = json.loads((asset_file(HAMPER_ASSET, 'newton_usd').parent/'collision_fit.json').read_text())
    angles, levels, radii = (np.asarray(fit[k], float) for k in ('angles', 'z_levels', 'radii'))
    order = np.argsort(angles)
    pose, centre = Rotation.from_euler('z', bag['yaw_deg'], degrees=True), np.asarray(bag['centre'], float)
    top = [np.r_[radii[-1, i]*np.cos(angles[i]), radii[-1, i]*np.sin(angles[i]), levels[-1]] for i in order]
    return [(centre+pose.apply(top[i]), centre+pose.apply(top[(i+1) % len(top)]), float(radius)) for i in range(len(top))]


def hamper_frame(bag):
    """The hamper's wire frames for cloth contact: its rigid collision capsules (`/Hamper/Collision/frame_*`, asset
    frame) at the bag's world pose. Returns [(a, b, radius)]."""
    from pxr import Usd, UsdGeom
    from humanoid_newton.runtime.project_catalog import asset_file
    stage = Usd.Stage.Open(str(asset_file(HAMPER_ASSET, 'newton_usd')))
    cache = UsdGeom.XformCache()
    root = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/Hamper')).GetInverse()).T
    pose, centre = Rotation.from_euler('z', bag['yaw_deg'], degrees=True), np.asarray(bag['centre'], float)
    out = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'Capsule' or not prim.GetName().startswith('frame_'):
            continue
        m = root@np.array(cache.GetLocalToWorldTransform(prim)).T  # column vectors, asset frame
        capsule = UsdGeom.Capsule(prim)
        half = np.eye(3)['XYZ'.index(capsule.GetAxisAttr().Get())]*capsule.GetHeightAttr().Get()/2
        a, b = m[:3, :3]@-half+m[:3, 3], m[:3, :3]@half+m[:3, 3]
        radius = capsule.GetRadiusAttr().Get()*float(np.linalg.norm(m[:3, :3], axis=0).mean())
        out.append((centre+pose.apply(a), centre+pose.apply(b), radius))
    return out


class _BodyFrame:
    """World pose (position, quaternion xyzw) -> wp.transform in a body's build frame; `points` for mesh vertices."""

    def __init__(self, rotation, translation):
        self.rotation, self.translation = rotation, np.asarray(translation, float)

    def __call__(self, p, q):
        p = self.rotation.inv().apply(np.asarray(p, float)-self.translation)
        q = (self.rotation.inv()*Rotation.from_quat(q)).as_quat()
        return wp.transform(wp.vec3(*map(float, p)), wp.quat(*map(float, q)))

    def points(self, v):
        return self.rotation.inv().apply(np.asarray(v, float)-self.translation)


def _prop_frame(builder, name):
    """A scene prop's body and its build frame (set_prop_masses' label rule); (-1, world) when the builder has none."""
    ids = [i for i, label in enumerate(builder.body_label) if f'/objects/{name}/' in label+'/']
    if len(ids) != 1:
        return -1, _BodyFrame(Rotation.identity(), np.zeros(3))
    pose = np.asarray(builder.body_q[ids[0]], float)
    return ids[0], _BodyFrame(Rotation.from_quat(pose[3:7]), pose[:3])



_EXACT_HAND_HULLS = {}


def _exact_hand_hulls():
    """Per hand body of the INSPIRE controller MJCF: each collision mesh geom's exact hull vertices in the body frame."""
    if not _EXACT_HAND_HULLS:
        import mujoco
        from scipy.spatial import ConvexHull
        from humanoid_newton.runtime.project_catalog import asset_file
        m = mujoco.MjModel.from_xml_path(str(asset_file('robot:g1', 'inspire_controller_mjcf')))
        for g in range(m.ngeom):
            body = m.body(int(m.geom_bodyid[g])).name
            if ('_hand_' not in body or not (m.geom_contype[g] or m.geom_conaffinity[g])
                    or int(m.geom_type[g]) != mujoco.mjtGeom.mjGEOM_MESH):
                continue
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].astype(float)
            w, x, y, z = m.geom_quat[g]
            v = Rotation.from_quat([x, y, z, w]).apply(v)+m.geom_pos[g]
            _EXACT_HAND_HULLS.setdefault(body, []).append(v[ConvexHull(v).vertices])
    return _EXACT_HAND_HULLS


def _containing_hull(hv, n=64):
    """A convex polytope containing the points hv with about the planes of an n-vertex hull: n farthest-point samples,
    their hull's face planes each pushed out until every point is inside; returns its vertices and outward faces."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    c = hv.mean(0)
    if len(hv) > n:
        pick = [int(np.argmax(np.linalg.norm(hv-c, axis=1)))]
        gap = np.linalg.norm(hv-hv[pick[0]], axis=1)
        while len(pick) < n:
            pick.append(int(np.argmax(gap)))
            gap = np.minimum(gap, np.linalg.norm(hv-hv[pick[-1]], axis=1))
        eq = ConvexHull(hv[pick]).equations.copy()
        eq[:, 3] -= np.maximum((hv@eq[:, :3].T+eq[:, 3]).max(0), 0.)
        pts = HalfspaceIntersection(eq, c).intersections
    else:
        pts = hv
    hull = ConvexHull(pts)
    v = pts[hull.vertices]
    remap = {int(k): j for j, k in enumerate(hull.vertices)}
    faces = []
    for tri, e in zip(hull.simplices, hull.equations):
        a, b, d = (remap[int(k)] for k in tri)
        if np.dot(np.cross(v[b]-v[a], v[d]-v[a]), e[:3]) < 0:
            b, d = d, b
        faces.append((a, b, d))
    return v, np.asarray(faces, np.int32)


def _contain_hand_shape(builder, i):
    """hand_hull_contain: shape i's source becomes the containing hull of the exact MJCF mesh it was made from (matched
    in its body's frame: the exact hull holding all of the shape's hull vertices most tightly). 1 if replaced."""
    import newton
    body = builder.body_label[builder.shape_body[i]].rsplit('/', 1)[-1] if builder.shape_body[i] >= 0 else None
    cands = _exact_hand_hulls().get(body, [])
    src = builder.shape_source[i]
    xf = np.asarray(builder.shape_transform[i], float); scale = np.asarray(builder.shape_scale[i], float)
    R = Rotation.from_quat(xf[3:7])
    v = R.apply(np.asarray(src.vertices, float)*scale)+xf[:3]  # body frame
    from scipy.spatial import ConvexHull
    best = None
    for hv in cands:
        eq = ConvexHull(hv).equations
        out = float((v@eq[:, :3].T+eq[:, 3]).max())  # <= ~0: the shape lies inside this exact hull
        if out < 5e-4 and (best is None or len(hv) and abs(out) < best[0]):
            best = (abs(out), hv)
    if best is None:
        print(f'Cloth: hand_hull_contain: no exact mesh matched shape {i} ({body}); kept', flush=True)
        return 0
    cv, faces = _containing_hull(best[1])
    local = R.inv().apply(cv-xf[:3])/scale
    mesh = newton.Mesh(local.astype(np.float32), faces.reshape(-1), compute_inertia=False, is_solid=True,
                       maxhullvert=src.maxhullvert)
    for name in ('has_inertia', 'mass', 'com', 'inertia'):
        if hasattr(src, name):
            setattr(mesh, name, getattr(src, name))
    builder.shape_source[i] = mesh
    return 1

def add_cloths(builder, cloths):
    """Coarse garment cloth (frozen, top pinned), the exact stand mesh, the hamper bag walls (bag_walls) and collision flags."""
    import newton
    cfg = cloths.cfg
    collide = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    hulls = 0
    bodies = 0
    contained = 0
    for i, label in enumerate(builder.shape_label):
        hand = is_robot(label) and '_hand_' in label
        body = is_robot(label) and not hand and cloths.body_contact  # the rest of the robot (body_contact)
        if body and int(builder.shape_flags[i]) & collide and builder.shape_type[i] in (newton.GeoType.MESH,
                                                                                       newton.GeoType.CONVEX_MESH):
            builder.shape_source[i] = builder.shape_source[i].compute_convex_hull()  # as MuJoCo collides it
            bodies += 1
        elif body:
            pass
        elif not hand and '/floor_collision' not in label:
            builder.shape_flags[i] = int(builder.shape_flags[i]) & ~collide
        elif (hand and cloths.hand_hulls and int(builder.shape_flags[i]) & collide
              and builder.shape_type[i] in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH)):
            # A guard: the INSPIRE vendor parts are thin rubber skins and hollow shells (solid volume 18-69 % of the
            # hull). In the eai clothes scene the hands' collision shapes are already 64-vertex
            # convex hulls (CONVEX_MESH) for rigid (Newton contacts) and cloth contact alike, and the vendor meshes
            # are visual only, so this changes nothing there (hand_shapes check).
            builder.shape_source[i] = builder.shape_source[i].compute_convex_hull()
            hulls += 1
            if cloths.hand_hull_contain:
                contained += _contain_hand_shape(builder, i)
    if cloths.hand_hulls:
        print(f'Cloth: {hulls} hand meshes as their convex hulls for cloth contact', flush=True)
    if cloths.hand_hull_contain:
        print(f'Cloth: {contained} of {hulls} hand hulls replaced by hulls containing the exact meshes (hand_hull_contain)',
              flush=True)
    if cloths.body_contact:
        print(f'Cloth: {bodies} other robot meshes as their convex hulls for cloth contact', flush=True)
    for k_, (g_, c_) in enumerate(zip(cloths.garments, cloths.coarse)):  # ClothSet.collar_slide_m (default none)
        d_ = float(getattr(cloths, 'collar_slide_m', {}).get(g_.name, 0.))
        if not d_ or k_ >= len(cloths.hooks):
            continue
        x_ = np.array(cloths.start_positions[k_], float)
        h_ = cloths.hooks[k_]
        a_, b_ = np.asarray(h_['start'], float), np.asarray(h_['end'], float)
        L_ = np.linalg.norm(b_-a_)
        u_ = (b_-a_)/L_
        s_ = np.clip((x_-a_)@u_, 0., L_)
        dist_ = np.linalg.norm(x_-(a_+s_[:, None]*u_), axis=1)
        w_ = np.clip(1.-(dist_-.03)/.07, 0., 1.)
        w_ = w_*w_*(3-2*w_)
        before_ = ((x_-a_)@u_)[dist_ < .05].max()-L_
        x_ += (d_*w_)[:, None]*u_
        cloths.start_positions[k_] = x_
        print(f'Cloth: {g_.name}: top round the hook slid out {d_*100:.1f} cm (collar_slide_m, {int((w_ > .99).sum())} '
              f'vertices fully); reach past the tip {before_*100:+.1f} -> {(((x_-a_)@u_)[dist_ < .05].max()-L_)*100:+.1f} cm', flush=True)
    for k_, (g_, c_) in enumerate(zip(cloths.garments, cloths.coarse)):  # ClothSet.collar_over_tip_m (default none)
        d_ = float(getattr(cloths, 'collar_over_tip_m', {}).get(g_.name, 0.))
        if not d_ or k_ >= len(cloths.hooks):
            continue
        x_ = np.array(cloths.start_positions[k_], float)
        n_ = len(c_.coarse(g_.v))
        h_ = cloths.hooks[k_]
        a_, b_ = np.asarray(h_['start'], float), np.asarray(h_['end'], float)
        L_ = np.linalg.norm(b_-a_)
        u_ = (b_-a_)/L_
        al_ = (x_[:n_]-a_)@u_
        rad_ = np.linalg.norm(x_[:n_]-a_-al_[:, None]*u_, axis=1)
        pins_ = np.asarray(c_.pins, int)
        sel_ = (rad_ < cloths.hook_bunch_m) & (al_ >= al_[pins_].min()-.01)
        sel_[pins_] = False
        to_ = np.minimum(al_[sel_]+d_, L_+cloths.hook_bunch_past_tip_m-.002)
        move_ = np.maximum(to_-al_[sel_], 0.)
        x_[:n_][sel_] += move_[:, None]*u_
        cloths.start_positions[k_] = x_
        print(f'Cloth: {g_.name}: {int(sel_.sum())} gathered-top vertices moved out along the hook by up to '
              f'{move_.max()*100 if len(move_) else 0:.1f} cm (collar_over_tip_m); now {(al_.max() if False else ((x_[:n_]-a_)@u_)[rad_ < .05].max())-L_:+.3f} m past the tip', flush=True)
    cloths.start = builder.particle_count
    cloths.body_bending = []
    cloths.loop_particles = []
    for k, (g, c, x) in enumerate(zip(cloths.garments, cloths.coarse, cloths.start_positions)):
        g_start, edge_start, tri_start = builder.particle_count, len(builder.edge_indices), len(builder.tri_indices)
        rest = cloths.to_world(c.coarse(g.v))
        tri = rest[c.faces]
        area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).sum()/2
        faces = c.faces
        mass = float(cloths.garment_mass_kg.get(g.name, cfg['mass_kg']))
        if cloths.loops:  # the loop after the garment's vertices and triangles
            # rest shape = the hung start shape, garment and loop alike: the package rest put the top vertices
            # 6-41 mm from their hung places, so the stitches started at 0.25-2.2 times their length and pulled the
            # collar into the branch; the scan is of the hung garment
            rest = np.asarray(x[:cloths.fills[k]['n']] if cloths.fills else x, float)
            faces = np.vstack([c.faces, cloths.loops[k]['faces']])
        builder.add_cloth_mesh(pos=wp.vec3(), rot=wp.quat_identity(), scale=1., vel=wp.vec3(),
                               vertices=rest.tolist(), indices=faces.ravel().tolist(), density=mass/area,
                               tri_ke=cfg['tri_ke'], tri_ka=cfg['tri_ka'], tri_kd=cfg['tri_kd'], edge_ke=cfg['edge_ke'],
                               edge_kd=cfg['edge_kd'], particle_radius=cfg['particle_radius_m'], label=g.name)
        # the body's bending before _materials stiffens the top band (set_state with relax_top_free restores it)
        cloths.body_bending.append((edge_start, np.array(builder.edge_bending_properties[edge_start:], np.float32),
                                    np.array(builder.edge_rest_angle[edge_start:], np.float32)))
        _materials(builder, cloths, g, c, g_start, edge_start, len(faces))  # faces: garment + loop triangles
        if cloths.loops:
            cloths.loop_particles.append(np.arange(g_start+len(c.coarse(g.v)), g_start+len(rest)))
        if cloths.fills:
            _add_fill(builder, cloths, cloths.fills[k], g_start, mass)
        for i, p in enumerate(x):  # approved settled hang instead of the rest shape
            builder.particle_q[g_start+i] = wp.vec3(*map(float, p))
        for i in range(g_start, builder.particle_count):  # frozen until a hand comes near
            builder.particle_flags[i] = int(builder.particle_flags[i]) & ~int(newton.ParticleFlags.ACTIVE)
        cloths.ranges.append((g_start, builder.particle_count))
        cloths.tri_ranges.append((tri_start, len(builder.tri_indices)))
        cloths.edge_ranges.append((edge_start, len(builder.edge_indices)))
        cloths.pins.append(g_start+c.pins)
        bunch = hook_bunch(cloths, k, np.asarray(x[:len(c.coarse(g.v))], float), c.pins)
        cloths.bunch.append(g_start+bunch)
        if len(bunch):
            print(f'Cloth: {g.name}: {len(bunch)} gathered-top vertices beyond its {len(c.pins)} pins ride the hook '
                  f'(hook_bunch)', flush=True)
    cloths.stop = builder.particle_count
    contact = builder.default_shape_cfg.copy()
    contact.mu, contact.density = .65, 0.  # density 0: a second contact representation, no mass on the prop
    v, f = cloths.stand_vertices, cloths.stand_faces
    if cloths.stand_capsules:  # the exact mesh only round the garments' hooks, where HookSupport moves the top
        f = f[near_hooks(cloths, v[f].mean(1), HOOK_CLEAR_M)]
    shapes = []
    # The cloth colliders ride on the props' rigid bodies (static at the layout pose, a pushed
    # hamper would leave its cloth walls behind). Without COLLIDE_SHAPES
    # SolverMuJoCo skips them (skip_visual_only_geoms), so the rigid contacts are unchanged. settle_hang's probe
    # builder has no prop bodies: static at the layout pose there.
    stand_body, to_stand = _prop_frame(builder, STAND)
    hamper_body, to_hamper = _prop_frame(builder, HAMPER)
    if cloths.loops:  # the hooks as capsules with full cloth contact: the loops hang on them
        for k, hook in enumerate(cloths.hooks):
            a, b = np.asarray(hook['start'], float), np.asarray(hook['end'], float)
            # The branch grows out of the stand: its root runs on to the nearest stand tube's axis, so a collar
            # stops there (a capsule ending at `start`, or 2.5 cm past it, let the collar slide down the 21 deg
            # branch and off its root)
            u = (b-a)/np.linalg.norm(b-a)
            best = None
            for p0, p1, _ in stand_capsules(cloths):
                w = np.clip((a-p0)@(p1-p0)/((p1-p0)@(p1-p0)), 0, 1)
                foot = p0+w*(p1-p0)
                if best is None or np.linalg.norm(foot-a) < np.linalg.norm(best-a):
                    best = foot
            back = float(np.clip((a-best)@u, .025, .10)) if best is not None else .025
            a = a-back*u
            q = Rotation.align_vectors([(b-a)/np.linalg.norm(b-a)], [[0., 0., 1.]])[0].as_quat()
            hook_cfg = contact.copy()
            hook_cfg.mu = HOOK_LOOP_MU**2/max(float(cloths.friction), 1e-6)
            shapes.append(builder.add_shape_capsule(
                stand_body, xform=to_stand((a+b)/2, q),
                radius=float(hook['radius_m']), half_height=float(np.linalg.norm(b-a)/2), cfg=hook_cfg,
                label=f'EKRAR_HookCapsule_{k}'))
    else:
        used, inverse = np.unique(f, return_inverse=True)
        local = to_stand.points(v[used])
        shapes.append(builder.add_shape_mesh(stand_body, mesh=newton.Mesh(local.astype(np.float32),
                                                                          inverse.ravel().astype(np.int32)),
                                             cfg=contact, label=STAND_CONTACT))
    if cloths.stand_capsules:
        for k, (a, b, radius) in enumerate(stand_capsules(cloths)):
            q = Rotation.align_vectors([(b-a)/np.linalg.norm(b-a)], [[0., 0., 1.]])[0].as_quat()  # capsule axis z
            shapes.append(builder.add_shape_capsule(
                stand_body, xform=to_stand((a+b)/2, q), radius=float(radius),
                half_height=float(np.linalg.norm(b-a)/2), cfg=contact, label=f'{STAND_CAPSULE}_{k:02d}'))
    # Hamper bag stand-in: thin boxes on the bag's fitted wall and bottom (bag_walls).
    for k, (p, q, half) in enumerate(bag_walls(cloths.hamper, sectors=cloths.bag_wall_sectors,
                                               thickness=cloths.bag_wall_m,
                                               inset=float(getattr(cloths, 'bag_wall_inset_m', 0.)))):
        shapes.append(builder.add_shape_box(hamper_body, xform=to_hamper(p, q),
                                            hx=float(half[0]), hy=float(half[1]), hz=float(half[2]), cfg=contact,
                                            label=f'HamperBagWall_{k:03d}'))
    if cloths.bag_rim_m > 0:  # the bag's rim (bag_rim)
        for k, (a, b, radius) in enumerate(bag_rim(cloths.hamper, cloths.bag_rim_m)):
            q = Rotation.align_vectors([(b-a)/np.linalg.norm(b-a)], [[0., 0., 1.]])[0].as_quat()
            shapes.append(builder.add_shape_capsule(
                hamper_body, xform=to_hamper((a+b)/2, q), radius=radius,
                half_height=float(np.linalg.norm(b-a)/2), cfg=contact, label=f'HamperRim_{k:02d}'))
    # The hamper's two U-shaped wire frames (its rigid collision capsules), so cloth draped over the rim cannot pass
    # through them.
    for k, (a, b, radius) in enumerate(hamper_frame(cloths.hamper)):
        q = Rotation.align_vectors([(b-a)/np.linalg.norm(b-a)], [[0., 0., 1.]])[0].as_quat()
        shapes.append(builder.add_shape_capsule(
            hamper_body, xform=to_hamper((a+b)/2, q), radius=float(radius),
            half_height=float(np.linalg.norm(b-a)/2), cfg=contact, label=f'HamperFrame_{k:02d}'))
    for shape in shapes:
        if builder.shape_label[shape] == STAND_CONTACT:
            builder.shape_sdf_target_voxel_size[shape] = STAND_SDF_VOXEL_M
            builder.shape_sdf_max_resolution[shape] = None
            builder.shape_sdf_narrow_band_range[shape] = STAND_SDF_BAND_M
    for shape in shapes:  # cloth contact only
        builder.shape_flags[shape] = (int(builder.shape_flags[shape]) | collide) & ~int(newton.ShapeFlags.COLLIDE_SHAPES)
    builder.color()  # triangle-graph colouring: 5 groups (8 with bending neighbours, same hang, 30% slower)


def _cloth_vbd(model, cloths):
    import newton
    _, newton_clothes = _package()
    cfg = cloths.cfg

    def own(keys, values):
        """Each vertex (edge) -> the triangles (edges) of its own garment: self contact only between garments."""
        if not cloths.self_contact:
            return None
        if cloths.self_contact_within:
            return loop_filters(keys is cloths.ranges)
        return {i-cloths.start if keys is cloths.ranges else i: set(range(*v))
                for k, v in zip(keys, values) for i in range(*k)}

    def loop_filters(vertices, reach=.06):
        """Self contact within a garment, except between its hook loop (with the stitches) and its own cloth within
        `reach` of the hook: the loop is sewn onto the gathered top it overlaps, and that contact pushed the collar
        into the branch and off it within 3 s (with it off the collar held). Vertex -> triangles to skip
        (`vertices`) or edge -> edges to skip."""
        if not cloths.loops:
            return None
        q = model.particle_q.numpy()
        tri, edges = model.tri_indices.numpy(), model.edge_indices.numpy()
        out = {}
        for k, lp in enumerate(cloths.loop_particles):
            loop = set(int(i) for i in lp)
            g0, g1 = cloths.ranges[k]
            idx = np.arange(g0, g1)
            near = set(int(i) for i in idx[near_hooks(cloths, q[idx], reach)]) | loop
            if vertices:
                t0, t1 = cloths.tri_ranges[k]
                t = np.arange(t0, t1)
                in_loop = np.array([any(int(v) in loop for v in tri[j]) for j in t])
                in_near = np.array([any(int(v) in near for v in tri[j]) for j in t])
                loop_t, near_t = set(t[in_loop].tolist()), set(t[in_near].tolist())
                for v in near:
                    out[v-cloths.start] = near_t if v in loop else loop_t
            else:
                e0, e1 = cloths.edge_ranges[k]
                e = np.arange(e0, e1)
                ends = edges[e0:e1, 2:]
                in_loop = np.array([int(a) in loop or int(b) in loop for a, b in ends])
                in_near = np.array([int(a) in near or int(b) in near for a, b in ends])
                loop_e, near_e = set(e[in_loop].tolist()), set(e[in_near].tolist())
                for j in e[in_near]:
                    out[int(j)] = near_e if in_loop[j-e0] else loop_e
        return out

    class ClothVBD(newton.solvers.SolverVBD):
        """VBD for the garment particles against the bodies' poses after the MuJoCo step (one-way), plus the
        package's air damping."""
        def __init__(self):
            # Newton 1.5.1 names (the package targets 1.6): self-contact radius = gap, margin = gap + margin.
            super().__init__(model, iterations=cloths.iterations, integrate_with_external_rigid_solver=True,
                             particle_enable_self_contact=cloths.self_contact,
                             friction_epsilon=cfg.get('friction_velocity_regularization_m_s', .01),
                             particle_self_contact_radius=cfg['self_contact_gap_m'],
                             particle_self_contact_margin=cfg['self_contact_margin_m']+cfg['self_contact_gap_m'],
                             particle_external_vertex_contact_filtering_map=own(cloths.ranges, cloths.tri_ranges),
                             particle_external_edge_contact_filtering_map=own(cloths.edge_ranges, cloths.edge_ranges))
            self.drag = float(cfg.get('air_drag_rate_per_s', 0.))
            self.cover = (wp.zeros(model.particle_count*model.shape_count, dtype=float, device=model.device)
                          if cloths.contact_share else None)
            self.stretch = _stretch_edges_of(model, cloths) if cloths.stretch_limit > 0 else None

        def _initialize_rigid_bodies(self, state_in, control, contacts, dt, refresh):
            """Newton's per-step contact set-up (each record's stiffness, damping and friction), then contact_share
            on the records it has just re-initialised (only then: a second pass would divide them again)."""
            fresh = refresh or (contacts is not None and
                                self.body_particle_contact_penalty_k.shape[0] < contacts.soft_contact_max)
            super()._initialize_rigid_bodies(state_in, control, contacts, dt, refresh)
            if self.cover is None or not fresh or contacts is None or contacts.soft_contact_max == 0:
                return
            self.cover.zero_()
            records = [contacts.soft_contact_count, contacts.soft_contact_indices, contacts.soft_contact_barycentric,
                       contacts.soft_contact_shape, int(model.shape_count)]
            body_q = state_in.body_q if state_in.body_q is not None else self._empty_body_q
            wp.launch(_contact_cover, dim=contacts.soft_contact_max, device=model.device,
                      inputs=records+[state_in.particle_q, model.particle_radius, model.shape_body, body_q,
                                      contacts.soft_contact_body_pos, contacts.soft_contact_normal, model.shape_margin,
                                      self.cover])
            wp.launch(_contact_share, dim=contacts.soft_contact_max, device=model.device,
                      inputs=records+[self.cover, self.body_particle_contact_penalty_k,
                                      self.body_particle_contact_material_ke, self.body_particle_contact_material_kd])

        def step(self, state_in, state_out, control, contacts, dt):
            super().step(state_in, state_out, control, contacts, dt)
            if self.stretch is not None:
                s = self.stretch
                for _ in range(max(int(cloths.stretch_iterations), 1)):
                    wp.launch(_stretch_edges, dim=s['edges'].shape[0], device=model.device,
                              inputs=[s['edges'], s['rest'], float(cloths.stretch_limit), model.particle_inv_mass,
                                      model.particle_flags, s['hanging'], s['fixed'], state_out.particle_q, s['delta'],
                                      s['count']])
                    wp.launch(_apply_delta, dim=model.particle_count, device=model.device,
                              inputs=[float(dt), s['delta'], s['count'], state_out.particle_q, state_out.particle_qd])
            if self.drag:
                wp.launch(newton_clothes.damp_air, dim=model.particle_count, device=model.device,
                          inputs=[state_out.particle_qd, float(np.exp(-self.drag*dt))])
    return ClothVBD()


def _cloth_pipeline(model, cloths):
    """Cloth contact pipeline (no rigid pairs) whose soft candidate pairs keep only the shapes that collide with
    cloth. Newton pairs every particle, edge and triangle with every shape and drops the others inside the kernels;
    the cloth collision flags are fixed when the scene is built (add_cloths). Edges and triangles (full surface)
    meet the hands, the hamper bag walls, the floor and the stand's tube capsules; the exact stand mesh round the
    garments' hooks (STAND_CONTACT) meets the vertices only: the hooks touch the hanging top, which kept the
    triangle pass (24 x 16 SDF samples per near triangle) at 0.5 ms every step."""
    import newton
    pipeline = newton.CollisionPipeline(
        model, broad_phase='explicit', shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=model.device),
        soft_contact_margin=.008, soft_contact_max=max(8192, min(262144, model.particle_count*32)),
        enable_rigid_soft_full_surface_contact=cloths.full_surface_contact)
    keep = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_PARTICLES)) != 0
    surface = keep & np.array([label != STAND_CONTACT for label in model.shape_label])
    for name, shapes in (('soft_rigid_contact_pairs', keep), ('soft_edge_rigid_pairs', surface),
                         ('soft_face_rigid_pairs', surface)):
        pairs = getattr(pipeline, name).numpy().reshape(-1, 2)
        setattr(pipeline, name, wp.array(pairs[shapes[pairs[:, 1]]], dtype=wp.vec2i, device=model.device))
    pipeline._soft_rigid_contact_pair_count = len(pipeline.soft_rigid_contact_pairs)  # launch size of the particle pass
    return pipeline


@wp.func
def _stand_motion(body_q: wp.array[wp.transform], body: int, build_inv: wp.transform):
    """The stand's motion since the build (current pose x build pose^-1): the hung rest, branch axis and up direction
    were taken at the build pose; identity without a stand body."""
    if body < 0:
        return wp.transform_identity()
    return wp.transform_multiply(body_q[body], build_inv)


@wp.kernel
def _hook_own_clear(particles: wp.array[wp.int32], garment: wp.array[wp.int32], hanging: wp.array[wp.int32],
                    hook_a: wp.array[wp.vec3], hook_b: wp.array[wp.vec3], hook_r: wp.array[float], clear: float,
                    q: wp.array[wp.vec3], qd: wp.array[wp.vec3], body_q: wp.array[wp.transform], body: int,
                    build_inv: wp.transform):
    """A hanging garment's top vertices (pins and riders) out of their own hook's branch after the hook placed them:
    the rail lifts the gathered top rigidly, so the fabric hanging under the branch rose through it (a 2 cm lift put
    a pin on the branch axis) and the tip showed under the lifted top; a
    real collar is stopped by the branch. Radial projection to the hook radius plus `clear` (per garment arrays,
    build frame); a vertex on the axis goes down; the velocity loses its inward part."""
    i = wp.tid()
    g = garment[i]
    if hanging[g] == 0:
        return
    p = particles[i]
    frame = _stand_motion(body_q, body, build_inv)
    x = q[p]
    a = wp.transform_point(frame, hook_a[g])
    axis = wp.transform_point(frame, hook_b[g]) - a
    length = wp.length(axis)
    axis = axis / length
    rel = x - (a + wp.clamp(wp.dot(x - a, axis), 0., length) * axis)
    dist = wp.length(rel)
    radius = hook_r[g] + clear
    if dist >= radius:
        return
    if dist < 1e-6:
        rel = wp.vec3(0., 0., -1.) - axis[2] * axis
        dist = wp.length(rel)
    n = rel / dist
    q[p] = x + n * (radius - dist)
    v = qd[p]
    qd[p] = v - wp.min(wp.dot(v, n), 0.) * n


@wp.kernel
def _hook_off_tubes(particles: wp.array[wp.int32], garment: wp.array[wp.int32], hanging: wp.array[wp.int32],
                    tube_a: wp.array[wp.vec3], tube_b: wp.array[wp.vec3], tube_r: wp.array[float], clear: float,
                    q: wp.array[wp.vec3], qd: wp.array[wp.vec3], body_q: wp.array[wp.transform], body: int,
                    build_inv: wp.transform):
    """A hanging garment's top vertices out of the stand's tubes (but the hooks) after the hook placed them: the hook
    places them after the cloth step, so the tubes' cloth contact never acted on them, and lifting BlackLinen's top
    dragged it 4 mm into the tube its hook grows from. Radial projection to the
    tube radius plus `clear`; the velocity loses its inward part."""
    i = wp.tid()
    if hanging[garment[i]] == 0:
        return
    p = particles[i]
    frame = _stand_motion(body_q, body, build_inv)
    x = q[p]
    for t in range(tube_r.shape[0]):
        a = wp.transform_point(frame, tube_a[t])
        axis = wp.transform_point(frame, tube_b[t]) - a
        length = wp.length(axis)
        axis = axis / length
        rel = x - (a + wp.clamp(wp.dot(x - a, axis), 0., length) * axis)
        dist = wp.length(rel)
        reach = tube_r[t] + clear
        if dist < reach and dist > 1.e-9:
            n = rel / dist
            x = x + (reach - dist) * n
            v = qd[p]
            qd[p] = v - wp.min(wp.dot(v, n), 0.) * n
    q[p] = x


@wp.kernel
def _hook_top_motion(particles: wp.array[wp.int32], garment: wp.array[wp.int32], hanging: wp.array[wp.int32],
                     rest: wp.array[wp.vec3], axis: wp.array[wp.vec3], up: wp.array[wp.vec3], mu: float,
                     slid: wp.array[float], q: wp.array[wp.vec3], lift: wp.array[float], slide: wp.array[float],
                     press: wp.array[float], body_q: wp.array[wp.transform], body: int, build_inv: wp.transform,
                     dbg: wp.array[wp.vec3]):
    """Per top vertex, its displacement off the branch (signed), its slide demand along the branch and its press onto
    it, summed per garment: the gathered top moves as one piece by the MEAN, with the rail
    friction on the garment's sums (_hook_top_resolve). A largest-lift rule ratchets upward (any vertex pushed up by
    the cloth lifts all) and unhooked both garments 0.15 s into the pre-settle."""
    i = wp.tid()
    g = garment[i]
    if hanging[g] == 0:
        return
    frame = _stand_motion(body_q, body, build_inv)
    a, u = wp.transform_vector(frame, axis[i]), wp.transform_vector(frame, up[i])
    d = q[particles[i]]-wp.transform_point(frame, rest[i])
    w_raw = wp.dot(d, u)
    side = d-wp.dot(d, a)*a-w_raw*u
    w = wp.max(w_raw, 0.)
    s_prev = slid[i]
    raw = wp.dot(d, a)-s_prev  # this vertex's demand along the branch (the cloth's pull this step)
    # the weight's share pressing this vertex onto the branch (at least HOOK_REST_PRESS_M): the top moves as one
    # piece, so the friction acts on the garment's summed demand with its summed press (_hook_top_resolve):
    # per-vertex friction then averaging let an internally strained top creep (vertices pulled +-2.4 mm a step by
    # the gathered band's own strain, each losing only its own 0.4-1 mm of friction: a net 0.06 mm a step towards the
    # tip took the untouched GreenLinen off its tip in 1.8 s)
    pressed = wp.max(wp.sqrt(w_raw*w_raw+wp.dot(side, side)), HOOK_REST_PRESS_M)
    dbg[i] = wp.vec3(raw, pressed, w_raw)  # diagnostics (HOOK_DEBUG)
    wp.atomic_add(lift, g, w_raw)
    wp.atomic_add(slide, g, raw)
    wp.atomic_add(press, g, pressed)


@wp.kernel
def _hook_top_resolve(count: wp.array[float], lift: wp.array[float], slide: wp.array[float], press: wp.array[float],
                      s_mean: wp.array[float], mu: float):
    """Per garment: the top's slide this step = its mean demand less `mu` times its mean press while it rests on the
    branch (mean lift under HOOK_LIFT_FREE_M; position-level Coulomb friction on the piece as a whole), never back
    past the hung rest. Leaves `slide` as the new mean slide times the count, as _hook_top_apply reads it."""
    g = wp.tid()
    if count[g] == 0.:
        return
    w = lift[g]/count[g]
    net = slide[g]/count[g]
    if w < HOOK_LIFT_FREE_M:
        net = wp.sign(net)*wp.max(wp.abs(net)-mu*press[g]/count[g], 0.)
    s = wp.max(s_mean[g]+net, 0.)
    s_mean[g] = s
    slide[g] = s*count[g]


@wp.kernel
def _hook_top_resolve_g(count: wp.array[float], lift: wp.array[float], slide: wp.array[float], press: wp.array[float],
                        s_mean: wp.array[float], mu_g: wp.array[float]):
    """_hook_top_resolve with the rail friction per garment (ClothSet.hook_grip_mu)."""
    g = wp.tid()
    if count[g] == 0.:
        return
    w = lift[g]/count[g]
    net = slide[g]/count[g]
    if w < HOOK_LIFT_FREE_M:
        net = wp.sign(net)*wp.max(wp.abs(net)-mu_g[g]*press[g]/count[g], 0.)
    s = wp.max(s_mean[g]+net, 0.)
    s_mean[g] = s
    slide[g] = s*count[g]


@wp.kernel
def _hook_top_apply(particles: wp.array[wp.int32], garment: wp.array[wp.int32], hanging: wp.array[wp.int32],
                    rest: wp.array[wp.vec3], axis: wp.array[wp.vec3], up: wp.array[wp.vec3], lift: wp.array[float],
                    slide: wp.array[float], count: wp.array[float], slid: wp.array[float], q: wp.array[wp.vec3],
                    qd: wp.array[wp.vec3], body_q: wp.array[wp.transform], body: int, build_inv: wp.transform):
    """Every top vertex of a hanging garment at its hung rest plus the garment's mean slide and mean lift (never
    below the branch); no sideways motion; velocities keep only the allowed directions."""
    i = wp.tid()
    g = garment[i]
    if hanging[g] == 0:
        return
    p = particles[i]
    frame = _stand_motion(body_q, body, build_inv)
    a, u = wp.transform_vector(frame, axis[i]), wp.transform_vector(frame, up[i])
    s, w = wp.max(slide[g]/count[g], 0.), wp.max(lift[g]/count[g], 0.)
    slid[i] = s
    q[p] = wp.transform_point(frame, rest[i])+s*a+w*u
    v = qd[p]
    vs, vw = wp.dot(v, a), wp.dot(v, u)
    if s == 0.:
        vs = wp.max(vs, 0.)
    if w == 0.:
        vw = wp.max(vw, 0.)
    qd[p] = vs*a+vw*u


@wp.kernel
def _hook_support(particles: wp.array[wp.int32], garment: wp.array[wp.int32], hanging: wp.array[wp.int32],
                  rest: wp.array[wp.vec3], axis: wp.array[wp.vec3], up: wp.array[wp.vec3], mu: float,
                  slid: wp.array[float], q: wp.array[wp.vec3], qd: wp.array[wp.vec3],
                  body_q: wp.array[wp.transform], body: int, build_inv: wp.transform):
    """The hook carries a hanging garment's top vertices: each may move from its hung rest position only along the
    branch towards the tip (s >= 0) and up off it (w >= 0, perpendicular to the branch); no sideways motion. While a
    vertex rests on the branch (w = 0), its slide along it this step loses `mu` times the displacement the branch
    took away (position-level Coulomb friction): a pull that presses the top onto the branch does not slide it."""
    i = wp.tid()
    if hanging[garment[i]] == 0:
        return
    p = particles[i]
    frame = _stand_motion(body_q, body, build_inv)
    a, u = wp.transform_vector(frame, axis[i]), wp.transform_vector(frame, up[i])
    r = wp.transform_point(frame, rest[i])
    d = q[p]-r
    w_raw = wp.dot(d, u)
    side = d-wp.dot(d, a)*a-w_raw*u
    w = wp.max(w_raw, 0.)
    s_prev = slid[i]  # own record: VBD overwrites the input state's positions while it steps
    slide = wp.dot(d, a)-s_prev
    if w < HOOK_LIFT_FREE_M:  # resting on the branch: at least the weight's friction (HOOK_REST_PRESS_M)
        pressed = wp.max(wp.sqrt(w_raw*w_raw+wp.dot(side, side)), HOOK_REST_PRESS_M)
        slide = wp.sign(slide)*wp.max(wp.abs(slide)-mu*pressed, 0.)
    s = wp.max(s_prev+slide, 0.)
    slid[i] = s
    q[p] = r+s*a+w*u
    v = qd[p]
    vs, vw = wp.dot(v, a), wp.dot(v, u)
    if s == 0.:
        vs = wp.max(vs, 0.)
    if w == 0.:
        vw = wp.max(vw, 0.)
    qd[p] = vs*a+vw*u


@wp.kernel
def _shape_sums(particles: wp.array[wp.int32], cluster: wp.array[wp.int32], garment: wp.array[wp.int32],
                active: wp.array[wp.int32], rest: wp.array[wp.vec3], mass: wp.array[float], q: wp.array[wp.vec3],
                msum: wp.array[float], xsum: wp.array[wp.vec3], asum: wp.array[wp.mat33]):
    """Per cluster of an awake garment (one entry per cluster member): mass, mass-weighted position sum and sum of
    m x r^T (r: the member's rest offset from the cluster's rest centroid, so this is the shape-matching moment matrix
    about the current centroid too)."""
    i = wp.tid()
    c = cluster[i]
    if active[garment[c]] == 0:
        return
    m, x = mass[particles[i]], q[particles[i]]
    wp.atomic_add(msum, c, m)
    wp.atomic_add(xsum, c, m*x)
    wp.atomic_add(asum, c, m*wp.outer(x, rest[i]))


@wp.kernel
def _shape_fit(garment: wp.array[wp.int32], active: wp.array[wp.int32], msum: wp.array[float],
               xsum: wp.array[wp.vec3], asum: wp.array[wp.mat33], centre: wp.array[wp.vec3],
               rotation: wp.array[wp.mat33]):
    """Best rigid placement of each cluster's rest shape: centroid and the rotation of the moment matrix's polar
    decomposition (SVD; the smallest singular direction flipped if it would reflect)."""
    c = wp.tid()
    if active[garment[c]] == 0:
        return
    centre[c] = xsum[c]/msum[c]
    u, s, v = wp.mat33(), wp.vec3(), wp.mat33()
    wp.svd3(asum[c], u, s, v)
    r = u*wp.transpose(v)
    if wp.determinant(r) < 0.:
        k = 0
        if s[1] < s[k]:
            k = 1
        if s[2] < s[k]:
            k = 2
        d = wp.vec3(1., 1., 1.)
        d[k] = -1.
        r = u*wp.diag(d)*wp.transpose(v)
    rotation[c] = r


@wp.kernel
def _shape_goals(particles: wp.array[wp.int32], cluster: wp.array[wp.int32], garment: wp.array[wp.int32],
                 active: wp.array[wp.int32], rest: wp.array[wp.vec3], centre: wp.array[wp.vec3],
                 rotation: wp.array[wp.mat33], goal: wp.array[wp.vec3], count: wp.array[float]):
    """Each member's place on its cluster's fitted rest shape, summed per particle (a particle is in several clusters)."""
    i = wp.tid()
    c = cluster[i]
    if active[garment[c]] == 0:
        return
    wp.atomic_add(goal, particles[i], rotation[c]*rest[i]+centre[c])
    wp.atomic_add(count, particles[i], 1.)


@wp.kernel
def _lra_project(anchor: wp.array[wp.int32], geo: wp.array[float], limit: float, flags: wp.array[wp.int32],
                 q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    """Long-range attachment (ClothSet.lra): a particle farther from its anchor (a pinned particle) than limit x its
    rest geodesic distance is put back on that sphere; the outward part of its velocity relative to the anchor goes."""
    p = wp.tid()
    a = anchor[p]
    if a < 0 or (flags[p] & 1) == 0:
        return
    d = q[p]-q[a]
    length = wp.length(d)
    m = geo[p]*limit
    if length <= m or length < 1.e-9:
        return
    n = d/length
    q[p] = q[a]+n*m
    vr = wp.dot(qd[p]-qd[a], n)
    if vr > 0.:
        qd[p] = qd[p]-vr*n


@wp.kernel
def _grip_pin(body: wp.array[wp.int32], local: wp.array[wp.vec3], previous: wp.array[wp.vec3],
              body_q: wp.array[wp.transform], dt: float, q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    """Pinned particles at their place in the palm frame, with the finite-difference velocity of that place."""
    p = wp.tid()
    b = body[p]
    if b < 0:
        return
    x = wp.transform_point(body_q[b], local[p])
    qd[p] = (x-previous[p])/dt
    q[p] = x
    previous[p] = x


@wp.kernel
def _contact_push(count: wp.array[int], indices: wp.array[wp.vec3i], bary: wp.array[wp.vec3],
                  normal: wp.array[wp.vec3], push: wp.array[wp.vec3], touches: wp.array[float],
                  normals: wp.array[wp.vec3], slots: wp.array[wp.int32], kept: int):
    """Per particle, the sum of its cloth contacts' normals (out of the shape) and their number; an edge or face contact
    counts for each of its corners. The first `kept` normals of each particle also go to `normals` (slot count in
    `slots`)."""
    c = wp.tid()
    if c >= count[0]:
        return
    idx = indices[c]
    w = bary[c]
    n = normal[c]
    for k in range(3):
        if idx[k] >= 0 and (k == 0 or w[k] > 0.):
            wp.atomic_add(push, idx[k], n)
            wp.atomic_add(touches, idx[k], 1.)
            slot = wp.atomic_add(slots, idx[k], 1)
            if slot < kept:
                normals[idx[k]*kept+slot] = n


def _skeleton_segments(model):
    """depenetrate_skeleton: per finger bone of both hands (index..pinky proximal and intermediate, thumb proximal,
    intermediate and distal) its segment in its body frame: origin to the next bone's origin (joint_X_p with
    joint_X_c undone), the last bone to its collision hulls' farthest vertex (95 %); with 7 points along it for
    _face_depenetrate's clearance. Returns (seg_a, seg_b, points per segment, body)."""
    labels = [str(l).rsplit('/', 1)[-1] for l in model.body_label]
    jp, jc = model.joint_parent.numpy(), model.joint_child.numpy()
    xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
    shape_body, xf, scale = model.shape_body.numpy(), model.shape_transform.numpy(), model.shape_scale.numpy()
    far = {}
    for i in range(len(shape_body)):
        b, src = int(shape_body[i]), model.shape_source[i]
        if b < 0 or src is None or not hasattr(src, 'vertices'):
            continue
        far.setdefault(b, []).append(Rotation.from_quat(xf[i, 3:7]).apply(np.asarray(src.vertices, float)*scale[i])
                                     + xf[i, :3])
    out = []
    for b, name in enumerate(labels):
        if '_hand_' not in name or name.endswith('proximal_base') or not any(
                f'_{f}_' in name for f in ('index', 'middle', 'ring', 'pinky', 'thumb')):
            continue
        kids = [j for j in range(len(jc)) if int(jp[j]) == b and '_hand_' in labels[int(jc[j])]]
        if kids:
            j = kids[0]
            Rp, Rc = Rotation.from_quat(xp[j, 3:7]), Rotation.from_quat(xc[j, 3:7])
            end = xp[j, :3]-(Rp*Rc.inv()).apply(xc[j, :3])  # the child's origin in this body's frame
        elif b in far:
            v = np.concatenate(far[b])
            end = v[np.argmax(np.linalg.norm(v, axis=1))]*.95
        else:
            continue
        end = np.asarray(end, float)
        if np.linalg.norm(end) < .005:
            continue
        out.append((np.zeros(3), end, np.linspace(0., 1., 7)[:, None]*end, b))
    return out


@wp.kernel
def _face_depenetrate(tris: wp.array[wp.vec3i], seg_a: wp.array[wp.vec3], seg_b: wp.array[wp.vec3],
                      vstart: wp.array[wp.int32], verts: wp.array[wp.vec3], body: wp.array[wp.int32],
                      body_q: wp.array[wp.transform], body_q0: wp.array[wp.transform], radius: wp.array[float],
                      flags: wp.array[wp.int32], q: wp.array[wp.vec3], q_start: wp.array[wp.vec3],
                      delta: wp.array[wp.vec3], count: wp.array[float]):
    """A cloth triangle crossed by a hand hull's axis (its principal axis over 90 % of its extent, body frame) moves
    along its normal until the hull's vertices over it (those whose projection falls on the triangle; all of them if
    none) lie its corners' contact radius beyond it, on the side the axis' midpoint was at the step start (the side the
    hull came from): fabric cannot pass through a finger (depenetrate_faces). Accumulated per corner (delta, count)."""
    t = wp.tid()
    i, j, k = tris[t][0], tris[t][1], tris[t][2]
    if (flags[i] & 1) == 0 and (flags[j] & 1) == 0 and (flags[k] & 1) == 0:
        return
    A, B, C = q[i], q[j], q[k]
    e1, e2 = B-A, C-A
    n = wp.cross(e1, e2)
    if wp.length(n) < 1.0e-12:
        return
    n = wp.normalize(n)
    r = wp.max(radius[i], wp.max(radius[j], radius[k]))
    for s in range(body.shape[0]):
        X = body_q[body[s]]
        pa = wp.transform_point(X, seg_a[s])
        d = wp.transform_point(X, seg_b[s])-pa
        h = wp.cross(d, e2)
        a = wp.dot(e1, h)
        if wp.abs(a) < 1.0e-12:
            continue
        f = 1./a
        o = pa-A
        u = f*wp.dot(o, h)
        g = wp.cross(o, e1)
        v = f*wp.dot(d, g)
        w = f*wp.dot(e2, g)
        if u < 0. or v < 0. or u+v > 1. or w < 0. or w > 1.:
            continue
        # side of the hull at the step start: its axis' midpoint against the triangle then
        A0 = q_start[i]
        n0 = wp.cross(q_start[j]-A0, q_start[k]-A0)
        mid0 = wp.transform_point(body_q0[body[s]], .5*(seg_a[s]+seg_b[s]))
        side = wp.sign(wp.dot(n0, mid0-A0))
        if side == 0.:
            side = wp.sign(wp.dot(n, pa+.5*d-A))
        # how far the triangle must move against `side` for the hull's vertices over it to clear it by r
        e11, e12, e22 = wp.dot(e1, e1), wp.dot(e1, e2), wp.dot(e2, e2)
        den = e11*e22-e12*e12
        need_over = float(-1.0e9)
        need_all = float(-1.0e9)
        for m in range(vstart[s], vstart[s+1]):
            x = wp.transform_point(X, verts[m])
            gap = r-side*wp.dot(n, x-A)
            need_all = wp.max(need_all, gap)
            y = x-A
            b1 = (e22*wp.dot(y, e1)-e12*wp.dot(y, e2))/den
            b2 = (e11*wp.dot(y, e2)-e12*wp.dot(y, e1))/den
            if b1 >= 0. and b2 >= 0. and b1+b2 <= 1.:
                need_over = wp.max(need_over, gap)
        need = need_over
        if need < -1.0e8:
            need = need_all
        if need <= 0.:
            continue
        move = -side*need*n
        for c in range(3):
            idx = tris[t][c]
            if (flags[idx] & 1) != 0:
                wp.atomic_add(delta, idx, move)
                wp.atomic_add(count, idx, 1.)


@wp.kernel
def _apply_delta(dt: float, delta: wp.array[wp.vec3], count: wp.array[float], q: wp.array[wp.vec3],
                 qd: wp.array[wp.vec3]):
    """Each particle moves by the mean of its accumulated corrections; its velocity takes the same correction."""
    p = wp.tid()
    if count[p] > 0.:
        m = delta[p]/count[p]
        q[p] = q[p]+m
        qd[p] = qd[p]+m/dt
        delta[p] = wp.vec3(0.)
        count[p] = 0.


@wp.kernel
def _edge_off_tubes(edges: wp.array[wp.vec2i], garment: wp.array[wp.int32], collar: wp.array[wp.int32],
                    hanging: wp.array[wp.int32], tube_a: wp.array[wp.vec3], tube_b: wp.array[wp.vec3],
                    tube_r: wp.array[float], tube_owner: wp.array[wp.int32], clear: float, flags: wp.array[wp.int32],
                    q: wp.array[wp.vec3], body_q: wp.array[wp.transform], body: int, build_inv: wp.transform,
                    delta: wp.array[wp.vec3], count: wp.array[float]):
    """A garment edge closer to a stand tube's axis than its radius + `clear` is moved off it along the separation
    (closest points of the edge and the axis), the move split over its ends as the point's barycentric weights ask (an
    inactive end does not move); accumulated per end (delta, count) for _apply_push (tube_edge_clear). The tubes
    include the garments' hooks (`tube_owner`: the garment hanging on it, -1 for the stand's tubes): a garment's
    collar edges (`collar`: both ends on its pinned top or next to it) stay threaded on its own hook while it hangs."""
    i = wp.tid()
    e = edges[i]
    k = garment[i]
    p0 = e[0]
    p1 = e[1]
    w0 = float(1.)
    w1 = float(1.)
    if (flags[p0] & 1) == 0:
        w0 = 0.
    if (flags[p1] & 1) == 0:
        w1 = 0.
    if w0 + w1 == 0.:
        return
    x0 = q[p0]
    d1 = q[p1] - x0
    frame = _stand_motion(body_q, body, build_inv)
    for t in range(tube_r.shape[0]):
        if tube_owner[t] == k and k >= 0 and collar[i] != 0 and hanging[k] != 0:
            continue
        a = wp.transform_point(frame, tube_a[t])
        d2 = wp.transform_point(frame, tube_b[t]) - a
        r = x0 - a
        aa = wp.dot(d1, d1)
        ee = wp.dot(d2, d2)
        f = wp.dot(d2, r)
        c = wp.dot(d1, r)
        bb = wp.dot(d1, d2)
        den = aa*ee - bb*bb
        s = float(0.)
        if den > 1.e-12:
            s = wp.clamp((bb*f - c*ee)/den, 0., 1.)
        u = (bb*s + f)/wp.max(ee, 1.e-12)
        if u < 0.:
            u = 0.
            s = wp.clamp(-c/wp.max(aa, 1.e-12), 0., 1.)
        elif u > 1.:
            u = 1.
            s = wp.clamp((bb - c)/wp.max(aa, 1.e-12), 0., 1.)
        sep = (x0 + s*d1) - (a + u*d2)
        dist = wp.length(sep)
        reach = tube_r[t] + clear
        if dist < reach and dist > 1.e-9:
            move = (reach - dist)*(sep/dist)
            v0 = w0*(1. - s)
            v1 = w1*s
            norm = v0*v0 + v1*v1
            if norm > 1.e-12:
                if v0 > 0.:
                    wp.atomic_add(delta, p0, move*(v0/norm))
                    wp.atomic_add(count, p0, 1.)
                if v1 > 0.:
                    wp.atomic_add(delta, p1, move*(v1/norm))
                    wp.atomic_add(count, p1, 1.)


@wp.kernel
def _apply_push(delta: wp.array[wp.vec3], count: wp.array[float], q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    """Each particle moves by the mean of its accumulated pushes; its velocity loses its part against the push."""
    p = wp.tid()
    if count[p] > 0.:
        m = delta[p]/count[p]
        q[p] = q[p]+m
        length = wp.length(m)
        if length > 1.e-12:
            n = m/length
            v = qd[p]
            qd[p] = v - wp.min(wp.dot(v, n), 0.)*n
        delta[p] = wp.vec3(0.)
        count[p] = 0.


@wp.func
def _bag_offset(x: wp.vec3, angles: wp.array[float], radii: wp.array2d[float], levels: wp.array[float]):
    """Radial offset (m) of a hamper-frame point from the fitted bag outline (bag_walls' collision_fit.json; angles
    ascending with the first repeated + 2 pi at the end), levels clamped."""
    n = angles.shape[0]
    theta = wp.atan2(x[1], x[0])
    while theta < angles[0]:
        theta = theta + 2.*wp.pi
    while theta >= angles[n-1]:
        theta = theta - 2.*wp.pi
    k = int(0)
    for j in range(n-1):
        if angles[j] <= theta:
            k = j
    wa = (theta - angles[k])/(angles[k+1] - angles[k])
    nl = levels.shape[0]
    z = wp.clamp(x[2], levels[0], levels[nl-1])
    m = int(0)
    for j in range(nl-1):
        if levels[j] <= z:
            m = j
    m = wp.min(m, nl-2)
    wz = (z - levels[m])/(levels[m+1] - levels[m])
    r0 = radii[m, k]*(1.-wa) + radii[m, k+1]*wa
    r1 = radii[m+1, k]*(1.-wa) + radii[m+1, k+1]*wa
    return wp.length(wp.vec2(x[0], x[1])) - (r0*(1.-wz) + r1*wz)


@wp.kernel
def _edge_over_wall(edges: wp.array[wp.vec2i], angles: wp.array[float], radii: wp.array2d[float],
                    levels: wp.array[float], wall: float, top: float, clear: float, centre: wp.vec3, yaw: float,
                    flags: wp.array[wp.int32], q: wp.array[wp.vec3], body_q: wp.array[wp.transform], body: int,
                    build_inv: wp.transform, delta: wp.array[wp.vec3], count: wp.array[float]):
    """A garment edge from inside the fitted bag outline to beyond its wall (bag_walls: `wall` thick, outwards) that
    crosses the wall's mid-surface below its top is lifted until that point is `clear` above the top, the lift split
    over its ends by barycentric weight (an inactive end does not move); accumulated for _apply_push (bag_edge_rim).
    Fabric draped over the bag rests on its rim; it cannot pass through the wall below it."""
    i = wp.tid()
    e = edges[i]
    p0 = e[0]
    p1 = e[1]
    w0 = float(1.)
    w1 = float(1.)
    if (flags[p0] & 1) == 0:
        w0 = 0.
    if (flags[p1] & 1) == 0:
        w1 = 0.
    if w0 + w1 == 0.:
        return
    motion = _stand_motion(body_q, body, build_inv)
    inv = wp.transform_inverse(motion)
    c = wp.cos(-yaw)
    sn = wp.sin(-yaw)
    g0 = wp.transform_point(inv, q[p0]) - centre
    g1 = wp.transform_point(inv, q[p1]) - centre
    l0 = wp.vec3(c*g0[0] - sn*g0[1], sn*g0[0] + c*g0[1], g0[2])
    l1 = wp.vec3(c*g1[0] - sn*g1[1], sn*g1[0] + c*g1[1], g1[2])
    if l0[2] < levels[0] or l1[2] < levels[0] or (l0[2] > top and l1[2] > top):
        return
    d0 = _bag_offset(l0, angles, radii, levels)
    d1 = _bag_offset(l1, angles, radii, levels)
    if not ((d0 < 0. and d1 > wall) or (d1 < 0. and d0 > wall)):
        return
    lo = float(0.)
    hi = float(1.)
    if d0 > d1:
        lo = 1.
        hi = 0.
    for _ in range(12):  # the point where the edge meets the wall's mid-surface
        mid = .5*(lo + hi)
        if _bag_offset(l0 + mid*(l1 - l0), angles, radii, levels) < .5*wall:
            lo = mid
        else:
            hi = mid
    s = .5*(lo + hi)
    zc = l0[2] + s*(l1[2] - l0[2])
    if zc >= top + clear:
        return
    move = wp.transform_vector(motion, wp.vec3(0., 0., top + clear - zc))
    v0 = w0*(1. - s)
    v1 = w1*s
    norm = v0*v0 + v1*v1
    if norm > 1.e-12:
        if v0 > 0.:
            wp.atomic_add(delta, p0, move*(v0/norm))
            wp.atomic_add(count, p0, 1.)
        if v1 > 0.:
            wp.atomic_add(delta, p1, move*(v1/norm))
            wp.atomic_add(count, p1, 1.)


@wp.kernel
def _stretch_edges(edges: wp.array[wp.vec2i], rest: wp.array[float], limit: float, inv_mass: wp.array[float],
                   flags: wp.array[wp.int32], hanging: wp.array[wp.int32], fixed: wp.array[wp.int32],
                   q: wp.array[wp.vec3], delta: wp.array[wp.vec3], count: wp.array[float]):
    """An edge of a garment off the hook (`hanging` 0) longer than `limit` times its rest length is shortened to it,
    split by inverse mass (an inactive particle does not move); accumulated per end (delta, count) for _apply_delta
    (stretch_limit)."""
    e = wp.tid()
    i, j = edges[e][0], edges[e][1]
    if hanging[i] != 0 or hanging[j] != 0:
        return
    wi, wj = float(0.), float(0.)
    if (flags[i] & 1) != 0 and fixed[i] == 0:  # 1: newton.ParticleFlags.ACTIVE; fixed: held hook tops (stretch_hanging)
        wi = inv_mass[i]
    if (flags[j] & 1) != 0 and fixed[j] == 0:
        wj = inv_mass[j]
    if wi+wj <= 0.:
        return
    d = q[j]-q[i]
    length = wp.length(d)
    excess = length-limit*rest[e]
    if excess <= 0.:
        return
    n = d/length
    if wi > 0.:
        wp.atomic_add(delta, i, n*(excess*wi/(wi+wj)))
        wp.atomic_add(count, i, 1.)
    if wj > 0.:
        wp.atomic_add(delta, j, -n*(excess*wj/(wi+wj)))
        wp.atomic_add(count, j, 1.)


def _stretch_edges_of(model, cloths):
    """The garments' triangle edges (each once) with their rest lengths, read back from the triangles' rest frames
    (Newton's tri_poses: the inverse of the rest edge pair in the triangle's plane), and the projection's buffers."""
    tris = model.tri_indices.numpy().reshape(-1, 3)
    rest_edges = np.linalg.inv(model.tri_poses.numpy().astype(float))  # columns: x1-x0, x2-x0 in the plane
    pairs, lengths = [], []
    for t0, t1 in sorted({(int(a), int(b)) for a, b in cloths.tri_ranges}):  # settle_hang's probe shares the list
        for t in range(t0, min(t1, len(tris))):
            a, b = rest_edges[t][:, 0], rest_edges[t][:, 1]
            i, j, k = (int(v) for v in tris[t])
            for (u, v), length in (((i, j), np.linalg.norm(a)), ((i, k), np.linalg.norm(b)),
                                   ((j, k), np.linalg.norm(b-a))):
                pairs.append((min(u, v), max(u, v)))
                lengths.append(length)
    pairs, lengths = np.asarray(pairs, np.int32), np.asarray(lengths, np.float32)
    pairs, first = np.unique(pairs, axis=0, return_index=True)
    device = model.device
    hanging = np.zeros(model.particle_count, np.int32)  # the garments start on their hooks (settle_hang too);
    fixed = np.zeros(model.particle_count, np.int32)    # stretch_hanging: the hook tops, held while hanging
    lengths = lengths[first]
    if getattr(cloths, 'stretch_hanging', False):
        tops = np.concatenate([np.asarray(t, int) for t in hook_tops(cloths)]) if len(cloths.pins) else np.zeros(0, int)
        fixed[tops-cloths.start] = int(not getattr(cloths, 'stretch_hanging_tops', False))
        q0 = model.particle_q.numpy().astype(float)  # the settled hang (add_cloths)
        hung = np.linalg.norm(q0[pairs[:, 1]]-q0[pairs[:, 0]], axis=1)
        limit = max(float(cloths.stretch_limit), 1e-6)
        print(f'Cloth stretch_hanging: {len(tops)} hook tops held; settled hang / rest edge length p50 '
              f'{np.median(hung/lengths):.3f} p99 {np.percentile(hung/lengths, 99):.3f} max {(hung/lengths).max():.3f}; '
              f'{int((hung > limit*lengths).sum())} edges allowed their hung length', flush=True)
        lengths = np.maximum(lengths, (hung/limit).astype(np.float32))
    else:
        for a, b in {(int(a), int(b)) for a, b in cloths.ranges}:  # ClothSolver.set_state updates it
            hanging[a-cloths.start:b-cloths.start] = 1
    return dict(edges=wp.array(pairs, dtype=wp.vec2i, device=device),
                rest=wp.array(lengths, dtype=float, device=device),
                hanging=wp.array(hanging, dtype=wp.int32, device=device),
                fixed=wp.array(fixed, dtype=wp.int32, device=device),
                delta=wp.zeros(model.particle_count, dtype=wp.vec3, device=device),
                count=wp.zeros(model.particle_count, dtype=float, device=device))


@wp.kernel
def _hand_depenetrate(planes: wp.array[wp.vec4], start: wp.array[wp.int32], body: wp.array[wp.int32],
                      body_q: wp.array[wp.transform], radius: wp.array[float], flags: wp.array[wp.int32], dt: float,
                      entry: int, body_q0: wp.array[wp.transform], q_start: wp.array[wp.vec3],
                      q: wp.array[wp.vec3], qd: wp.array[wp.vec3], inelastic: int):
    """A simulated cloth particle found inside a hand collision hull (the convex hulls the cloth meets) leaves it by
    the shallowest face to its contact radius outside, its velocity taking the same correction (hand_depenetrate).
    With `entry` (depenetrate_entry) only faces it was outside of at the step start (its start position against the
    hull's start pose: the side it came from) are candidates, if there is one."""
    p = wp.tid()
    if (flags[p] & 1) == 0:  # 1: newton.ParticleFlags.ACTIVE
        return
    x = q[p]
    x0 = x
    for s in range(body.shape[0]):
        X = body_q[body[s]]
        local = wp.transform_point(wp.transform_inverse(X), x)
        best = float(-1.0e9)
        n = wp.vec3(0.)
        for i in range(start[s], start[s+1]):
            e = planes[i]
            h = e[0]*local[0]+e[1]*local[1]+e[2]*local[2]+e[3]
            if h > best:
                best = h
                n = wp.vec3(e[0], e[1], e[2])
        if best < 0. and entry != 0:  # the shallowest face of those it was outside of at the step start
            before = wp.transform_point(wp.transform_inverse(body_q0[body[s]]), q_start[p])
            side = float(-1.0e9)
            m = wp.vec3(0.)
            for i in range(start[s], start[s+1]):
                e = planes[i]
                if e[0]*before[0]+e[1]*before[1]+e[2]*before[2]+e[3] > 0.:
                    h = e[0]*local[0]+e[1]*local[1]+e[2]*local[2]+e[3]
                    if h > side:
                        side = h
                        m = wp.vec3(e[0], e[1], e[2])
            if side > -1.0e8:
                best = side
                n = m
        if best < 0.:  # inside every face: out through the chosen one
            x = wp.transform_point(X, local+n*(radius[p]-best))
            if inelastic != 0:  # depenetrate_inelastic: at least the hull's normal velocity at that point
                nw = wp.transform_vector(X, n)
                vh = (wp.transform_point(X, local)-wp.transform_point(body_q0[body[s]], local))/dt
                v = qd[p]
                qd[p] = v+(wp.max(wp.dot(v, nw), wp.dot(vh, nw))-wp.dot(v, nw))*nw
    if x[0] != x0[0] or x[1] != x0[1] or x[2] != x0[2]:
        q[p] = x
        if inelastic == 0:
            qd[p] = qd[p]+(x-x0)/dt


@wp.kernel
def _contact_cover(count: wp.array[int], indices: wp.array[wp.vec3i], bary: wp.array[wp.vec3],
                   shape: wp.array[int], n_shapes: int, q: wp.array[wp.vec3], radius: wp.array[float],
                   shape_body: wp.array[int], body_q: wp.array[wp.transform], body_pos: wp.array[wp.vec3],
                   normal: wp.array[wp.vec3], margin: wp.array[float], cover: wp.array[float]):
    """Per particle and shape, the share of the step's touching cloth contact records it carries: 1 for its vertex
    record, its barycentric weight in each edge or face record (contact_share). Only records in contact count (depth
    as Newton's contact law, at the step's start): Newton also keeps the records within the detection margin, which
    carry no force (counted, they thinned a garment's contact with a stand tube until coarse edges sank 3 mm into it)."""
    c = wp.tid()
    s = shape[c]
    if c >= count[0] or s < 0:
        return
    idx = indices[c]
    w = bary[c]
    if idx[1] < 0:
        w = wp.vec3(1., 0., 0.)
    x = wp.vec3(0.)
    r = float(0.)
    for k in range(3):
        if idx[k] >= 0:
            x += w[k]*q[idx[k]]
            r = wp.max(r, radius[idx[k]])
    bx = body_pos[c]
    if shape_body[s] >= 0:
        bx = wp.transform_point(body_q[shape_body[s]], bx)
    if r+margin[s]-wp.dot(normal[c], x-bx) <= 0.:
        return
    for k in range(3):
        if idx[k] >= 0:
            wp.atomic_add(cover, idx[k]*n_shapes+s, w[k])


@wp.kernel
def _contact_share(count: wp.array[int], indices: wp.array[wp.vec3i], bary: wp.array[wp.vec3],
                   shape: wp.array[int], n_shapes: int, cover: wp.array[float], penalty_k: wp.array[float],
                   material_ke: wp.array[float], material_kd: wp.array[float]):
    """Divide each record's stiffness and damping by its corners' (weighted) cover against that shape, never by less
    than 1: a particle then carries one share of the contact law per surface it touches, however many vertex, edge
    and face records in contact sample it (contact_share)."""
    c = wp.tid()
    if c >= count[0] or shape[c] < 0:
        return
    idx = indices[c]
    total = float(0.)
    if idx[1] < 0:
        total = cover[idx[0]*n_shapes+shape[c]]
    else:
        w = bary[c]
        for k in range(3):
            if idx[k] >= 0:
                total += w[k]*cover[idx[k]*n_shapes+shape[c]]
    scale = 1./wp.max(total, 1.)
    penalty_k[c] = penalty_k[c]*scale
    material_ke[c] = material_ke[c]*scale
    material_kd[c] = material_kd[c]*scale


@wp.kernel
def _shape_pull(goal: wp.array[wp.vec3], count: wp.array[float], flags: wp.array[wp.int32], alpha: float, dt: float,
                push: wp.array[wp.vec3], touches: wp.array[float], normals: wp.array[wp.vec3],
                slots: wp.array[wp.int32], kept: int, each: int, q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    """Move each simulated particle `alpha` of the way to the mean of its clusters' goals; the velocity takes the same
    correction (position-based), so a held garment does not keep falling through the pull. A particle in contact is not
    pulled into the surface it touches (the inward part along its mean contact normal is dropped; with `each`, then
    along each of its first `kept` normals, twice over), and one held between opposing surfaces (mean normal under half
    its length: a pinch, a fold in a corner) is not pulled at all."""
    p = wp.tid()
    if count[p] == 0. or (flags[p] & 1) == 0:  # 1: newton.ParticleFlags.ACTIVE (kinematic particles keep their place)
        return
    d = alpha*(goal[p]/count[p]-q[p])
    if touches[p] > 0.:
        m = push[p]/touches[p]
        length = wp.length(m)
        if length < .5:
            return
        n = m/length
        inward = wp.dot(d, n)
        if inward < 0.:
            d = d-inward*n
        if each != 0:
            for _ in range(2):
                for s in range(wp.min(slots[p], kept)):
                    ns = normals[p*kept+s]
                    inward = wp.dot(d, ns)
                    if inward < 0.:
                        d = d-inward*ns
    q[p] = q[p]+d
    qd[p] = qd[p]+d/dt


@wp.kernel
def _hook_contact(particles: wp.array[wp.int32], garment: wp.array[wp.int32], hanging: wp.array[wp.int32],
                  start: wp.array[wp.vec3], end: wp.array[wp.vec3], radius: wp.array[float], mu: float,
                  prev: wp.array[wp.vec3], touching: wp.array[wp.int32], q: wp.array[wp.vec3],
                  qd: wp.array[wp.vec3]):
    """A hanging garment's top vertex against its hook branch as a solid capsule of `radius` (branch plus cloth
    thickness): pushed out along the normal when inside, this step's tangential travel shortened by `mu` times the
    push (position-level Coulomb friction), the inward velocity removed. Every other motion is free, so lifting,
    sliding off the tip or pulling the top round the branch takes it off."""
    i = wp.tid()
    if hanging[garment[i]] == 0:
        return
    p = particles[i]
    x = q[p]
    a, b = start[i], end[i]
    ab = b-a
    s = wp.clamp(wp.dot(x-a, ab)/wp.dot(ab, ab), 0., 1.)
    r = x-(a+s*ab)
    dist = wp.length(r)
    touching[i] = 0
    if dist < radius[i]+.002:  # within 2 mm of the surface: on the hook
        touching[i] = 1
    if dist < radius[i] and dist > 1.e-9:
        n = r/dist
        depth = radius[i]-dist
        x = x+n*depth
        dx = x-prev[i]
        tang = dx-wp.dot(dx, n)*n
        lt = wp.length(tang)
        f = float(0.)
        if lt > 0.:
            f = wp.min(mu*depth/lt, 1.)
        x = x-tang*f
        v = qd[p]
        vn = wp.dot(v, n)
        if vn < 0.:
            v = v-vn*n
        v = v-(v-wp.dot(v, n)*n)*f  # the tangential velocity loses the same share
        q[p] = x
        qd[p] = v
    prev[i] = q[p]


def hook_bunch(cloths, k, x, pins):
    """The gathered top round garment k's hook beyond its pins (ClothSet.hook_bunch_m): the coarse vertices whose start
    positions `x` lie within hook_bunch_m of the branch axis, from 1 cm below the pins' lowest place along the branch to
    hook_bunch_past_tip_m past the tip, that are not pins. They ride the hook with the pins (HookSupport: slide, lift,
    release together), as the gathered collar the hook's tip sits in. Garment-local indices."""
    if cloths.hook_bunch_m <= 0 or k >= len(cloths.hooks) or not len(pins):
        return np.zeros(0, int)
    h = cloths.hooks[k]
    a, b = np.asarray(h['start'], float), np.asarray(h['end'], float)
    length = np.linalg.norm(b-a)
    u = (b-a)/length
    along = (x-a)@u
    radial = np.linalg.norm(x-a-along[:, None]*u, axis=1)
    sel = (radial < cloths.hook_bunch_m) & (along >= along[pins].min()-.01) & (along <= length+cloths.hook_bunch_past_tip_m)
    sel[np.asarray(pins, int)] = False
    return np.flatnonzero(sel)


def hook_tops(cloths):
    """Per garment the global particle indices HookSupport carries: its pins and its hook bunch (hook_bunch)."""
    return [np.concatenate([np.asarray(p, int), np.asarray(cloths.bunch[k], int) if k < len(cloths.bunch) else
                            np.zeros(0, int)]) for k, p in enumerate(cloths.pins)]


class HookSupport:
    """Hook contact for the hanging garments' top vertices (module docstring): `apply` after every cloth step,
    `off_hook` from the host to decide the release. The pins decide (their mean lift and slide, the release rule); the
    hook bunch (hook_bunch, rigid_top only) rides along: placed at its rest offsets plus the pins' mean slide and lift,
    released with them, without a vote (as rows it ratcheted GreenLinen off its hook untouched: its rows above the branch carry no friction; and it
    diluted BlackLinen's lift)."""

    def __init__(self, model, cloths):
        q = model.particle_q.numpy()
        rows, riders = [], []
        for k, (pins, hook) in enumerate(zip(cloths.pins, cloths.hooks)):
            a = (hook['end']-hook['start'])/np.linalg.norm(hook['end']-hook['start'])
            u = np.array([0., 0., 1.])-a[2]*a
            u /= np.linalg.norm(u)
            rows += [(int(p-cloths.start), k, q[p-cloths.start], a, u) for p in pins]
            if k < len(cloths.bunch) and cloths.hook_rigid_top:
                riders += [(int(p-cloths.start), k, q[p-cloths.start], a, u) for p in cloths.bunch[k]]
        self.hooks, self.start = cloths.hooks, cloths.start
        # the hooks move with the stand body (rail modes), so a pushed stand takes them along
        ids = [i for i, label in enumerate(model.body_label) if f'/objects/{STAND}/' in label+'/']
        self.body = ids[0] if len(ids) == 1 else -1
        build = model.body_q.numpy()[self.body] if self.body >= 0 else np.r_[0., 0., 0., 0., 0., 0., 1.]
        self.build = (Rotation.from_quat(build[3:7]), np.asarray(build[:3], float))
        self.build_inv = wp.transform_inverse(wp.transform(wp.vec3(*map(float, build[:3])),
                                                           wp.quat(*map(float, build[3:7]))))
        self.particles = wp.array([r[0] for r in rows], dtype=wp.int32, device=model.device)
        self.garment = wp.array([r[1] for r in rows], dtype=wp.int32, device=model.device)
        self.rest, self.axis, self.up = (wp.array(np.array([r[j] for r in rows]), dtype=wp.vec3, device=model.device)
                                         for j in (2, 3, 4))
        self.hanging = wp.zeros(len(cloths.pins), dtype=wp.int32, device=model.device)
        self.slid = wp.zeros(len(rows), dtype=float, device=model.device)  # per top vertex: slide along the branch
        self.pins = [p-cloths.start for p in cloths.pins]
        self.riders = None  # the hook bunch: (particles, garment, rest, axis, up, slid), carried by the pins' means
        if riders:
            self.riders = tuple(wp.array(np.array([r[j] for r in riders]), dtype=t, device=model.device)
                                for j, t in ((0, wp.int32), (1, wp.int32), (2, wp.vec3), (3, wp.vec3), (4, wp.vec3)))
            self.riders += (wp.zeros(len(riders), dtype=float, device=model.device),)
        # per garment: summed top-vertex lift and slide (rigid_top uses their means) and the number of top vertices
        self.lift = wp.zeros(len(cloths.pins), dtype=float, device=model.device)
        self.slide = wp.zeros(len(cloths.pins), dtype=float, device=model.device)
        self.press = wp.zeros(len(cloths.pins), dtype=float, device=model.device)  # summed press this step
        self.s_mean = wp.zeros(len(cloths.pins), dtype=float, device=model.device)  # the top's slide (one piece)
        self.count = wp.array([float(len(p)) for p in cloths.pins], dtype=float, device=model.device)
        self.rigid_top = cloths.hook_rigid_top
        self.mode = getattr(cloths, 'hook_mode', 'rail')
        self.mu_g = (wp.full(len(cloths.pins), HOOK_FRICTION, dtype=float, device=model.device)
                     if float(getattr(cloths, 'hook_grip_mu', -1.)) >= 0 else None)  # ClothSet.hook_grip_mu
        self.loops = [np.asarray(lp)-cloths.start for lp in getattr(cloths, 'loop_particles', [])]
        self.loop_radius = [float(h['radius_m'])+float(cloths.cfg['particle_radius_m']) for h in cloths.hooks]
        # the stand's tubes (but the hooks) for _hook_off_tubes, at the build pose; clearance: half the cloth's contact
        # radius (the hung top rests 11 mm off the tube beside BlackLinen's hook, the full 12 mm would move it at rest)
        tubes = stand_capsules(cloths)
        self.tube_a = wp.array(np.array([t[0] for t in tubes]), dtype=wp.vec3, device=model.device)
        self.tube_b = wp.array(np.array([t[1] for t in tubes]), dtype=wp.vec3, device=model.device)
        self.tube_r = wp.array(np.array([t[2] for t in tubes]), dtype=float, device=model.device)
        self.tube_clear, self.clear_tubes = .5*float(cloths.cfg['particle_radius_m']), cloths.hook_clear_tubes
        # the own hook's branch, build frame, for _hook_own_clear (the fabric under the branch cannot rise through it)
        self.hook_a = wp.array(np.array([np.asarray(h['start'], float) for h in cloths.hooks]), dtype=wp.vec3, device=model.device)
        self.hook_b = wp.array(np.array([np.asarray(h['end'], float) for h in cloths.hooks]), dtype=wp.vec3, device=model.device)
        self.hook_r = wp.array([float(h['radius_m']) for h in cloths.hooks], dtype=float, device=model.device)
        self.own_clear = float(cloths.cfg['particle_radius_m'])
        if self.mode == 'contact':  # the branch as a capsule: hook radius plus the cloth's contact radius
            cloth_r = float(cloths.cfg['particle_radius_m'])
            index = [k for k, pins in enumerate(cloths.pins) for _ in pins]
            self.hook_start = wp.array(np.array([cloths.hooks[k]['start'] for k in index]), dtype=wp.vec3, device=model.device)
            self.hook_end = wp.array(np.array([cloths.hooks[k]['end'] for k in index]), dtype=wp.vec3, device=model.device)
            self.hook_radius = wp.array([float(cloths.hooks[k]['radius_m'])+cloth_r for k in index], dtype=float,
                                        device=model.device)
            self.prev = wp.array(np.array([r[2] for r in rows]), dtype=wp.vec3, device=model.device)
            self.touching = wp.zeros(len(rows), dtype=wp.int32, device=model.device)

    def set_hanging(self, garment, value):
        flags = self.hanging.numpy()
        flags[garment] = int(value)
        self.hanging.assign(flags)
        slid = self.slid.numpy()
        slid[self.garment.numpy() == garment] = 0.
        self.slid.assign(slid)
        s_mean = self.s_mean.numpy()
        s_mean[garment] = 0.
        self.s_mean.assign(s_mean)
        if self.riders is not None:
            slid = self.riders[5].numpy()
            slid[self.riders[1].numpy() == garment] = 0.
            self.riders[5].assign(slid)

    def apply(self, state):
        if self.mode == 'loop':  # the loops hang on the hook capsules by cloth contact alone
            return
        if self.mode == 'contact':
            wp.launch(_hook_contact, dim=len(self.particles), device=self.particles.device,
                      inputs=[self.particles, self.garment, self.hanging, self.hook_start, self.hook_end,
                              self.hook_radius, HOOK_FRICTION, self.prev, self.touching, state.particle_q,
                              state.particle_qd])
            return
        n, device = len(self.particles), self.particles.device
        if not self.rigid_top:  # each top vertex on its own
            wp.launch(_hook_support, dim=n, device=device,
                      inputs=[self.particles, self.garment, self.hanging, self.rest, self.axis, self.up, HOOK_FRICTION,
                              self.slid, state.particle_q, state.particle_qd, state.body_q, self.body, self.build_inv])
        else:
            self.lift.zero_(); self.slide.zero_(); self.press.zero_()
            if not hasattr(self, 'dbg'):
                self.dbg = wp.zeros(n, dtype=wp.vec3, device=device)
                self.debug_calls = 0
            wp.launch(_hook_top_motion, dim=n, device=device,
                      inputs=[self.particles, self.garment, self.hanging, self.rest, self.axis, self.up, HOOK_FRICTION,
                              self.slid, state.particle_q, self.lift, self.slide, self.press, state.body_q, self.body,
                              self.build_inv, self.dbg])
            if self.mu_g is not None:  # ClothSet.hook_grip_mu
                wp.launch(_hook_top_resolve_g, dim=len(self.count), device=device,
                          inputs=[self.count, self.lift, self.slide, self.press, self.s_mean, self.mu_g])
            else:
                wp.launch(_hook_top_resolve, dim=len(self.count), device=device,
                          inputs=[self.count, self.lift, self.slide, self.press, self.s_mean, HOOK_FRICTION])
            if os.environ.get('HOOK_DEBUG'):
                self.debug_calls += 1
                if self.debug_calls % int(os.environ.get('HOOK_DEBUG_EVERY', '1')) == 0:
                    g_, d_, s_ = self.garment.numpy(), self.dbg.numpy(), self.slid.numpy()
                    for k_ in np.unique(g_):
                        if self.hanging.numpy()[k_]:
                            m_ = g_ == k_
                            print(f'HOOK_DEBUG call {self.debug_calls} garment {k_}: raw step mm {np.round(d_[m_, 0]*1000, 3).tolist()} '
                                  f'pressed mm {np.round(d_[m_, 1]*1000, 3).tolist()} w_raw mm {np.round(d_[m_, 2]*1000, 2).tolist()} slid mm {np.round(s_[m_]*1000, 2).tolist()[:2]}', flush=True)
            wp.launch(_hook_top_apply, dim=n, device=device,
                      inputs=[self.particles, self.garment, self.hanging, self.rest, self.axis, self.up, self.lift,
                              self.slide, self.count, self.slid, state.particle_q, state.particle_qd, state.body_q,
                              self.body, self.build_inv])
            if self.riders is not None:  # the hook bunch carried by the pins' means
                rp, rg, rr, ra, ru, rs = self.riders
                wp.launch(_hook_top_apply, dim=len(rp), device=device,
                          inputs=[rp, rg, self.hanging, rr, ra, ru, self.lift, self.slide, self.count, rs,
                                  state.particle_q, state.particle_qd, state.body_q, self.body, self.build_inv])
            for pp, gg in ((self.particles, self.garment),)+(((self.riders[0], self.riders[1]),) if self.riders is not None else ()):
                wp.launch(_hook_own_clear, dim=len(pp), device=device,  # not through the own branch
                          inputs=[pp, gg, self.hanging, self.hook_a, self.hook_b, self.hook_r, self.own_clear,
                                  state.particle_q, state.particle_qd, state.body_q, self.body, self.build_inv])
        if self.clear_tubes:
            wp.launch(_hook_off_tubes, dim=n, device=device,
                      inputs=[self.particles, self.garment, self.hanging, self.tube_a, self.tube_b, self.tube_r,
                              self.tube_clear, state.particle_q, state.particle_qd, state.body_q, self.body,
                              self.build_inv])
            if self.riders is not None and self.rigid_top:
                rp, rg = self.riders[:2]
                wp.launch(_hook_off_tubes, dim=len(rp), device=device,
                          inputs=[rp, rg, self.hanging, self.tube_a, self.tube_b, self.tube_r, self.tube_clear,
                                  state.particle_q, state.particle_qd, state.body_q, self.body, self.build_inv])

    def to_build(self, x, body_q):
        """World points -> where they would be had the stand stayed at its build pose (rail modes' hook geometry)."""
        if self.body < 0 or body_q is None:
            return x
        rotation, translation = self.build
        now = body_q[self.body]
        return rotation.apply(Rotation.from_quat(now[3:7]).inv().apply(x-now[:3]))+translation

    def off_hook(self, garment, q, body_q=None):
        """Every top vertex above the branch's upper surface (at its own place along the branch) or past the tip;
        'contact' mode: no top vertex within 1 cm of the branch surface. `body_q`: the bodies now (the rail hooks
        move with the stand)."""
        if self.mode == 'loop':  # no loop vertex within 1 cm of the branch surface
            hook = self.hooks[garment]
            x = q[self.loops[garment]]
            a, b = hook['start'], hook['end']
            s = np.clip((x-a)@(b-a)/((b-a)@(b-a)), 0, 1)
            dist = np.linalg.norm(x-(a+s[:, None]*(b-a)), axis=1)
            return bool(np.all(dist > self.loop_radius[garment]+.01))
        if self.mode == 'contact':
            hook = self.hooks[garment]
            x = q[self.pins[garment]]
            a, b = hook['start'], hook['end']
            s = np.clip((x-a)@(b-a)/((b-a)@(b-a)), 0, 1)
            dist = np.linalg.norm(x-(a+s[:, None]*(b-a)), axis=1)
            return bool(np.all(dist > float(self.hook_radius.numpy()[0])+.01))
        hook = self.hooks[garment]
        x = self.to_build(q[self.pins[garment]], body_q)
        length = np.linalg.norm(hook['end']-hook['start'])
        a = (hook['end']-hook['start'])/length
        t = (x-hook['start'])@a
        top = hook['start'][2]+np.clip(t, 0, length)*a[2]+hook['radius_m']/np.sqrt(1-a[2]**2)
        return bool(np.all((x[:, 2] > top) | (t > length)))


class ShapeKeeper:
    """Starched linen ("like starched linen: it bends, but slowly, and follows the hand as a whole").
    After every cloth step each awake garment is pulled toward its own hung shape, region by region: overlapping
    clusters (every vertex within `cluster_m` of a centre; centres by farthest-point sampling of the hung shape) are each
    rigidly placed to best fit their current vertices (shape matching, Mueller et al. 2005), and every vertex moves
    alpha = 1 - exp(-dt/relax_s) of the way to the mean of its clusters' goals. A cluster keeps its own shape and
    carries its neighbours, so lifting part of a garment lifts the rest; between clusters the garment bends, and a bend
    relaxes back over about relax_s. One cluster for the whole garment (relax 0.3 s) makes it a
    plank that flipped over the hand. relax_s 0 disables it."""

    def __init__(self, model, cloths, relax_s, cluster_m):
        q, mass = model.particle_q.numpy(), model.particle_mass.numpy()
        particles, cluster, garment, rest = [], [], [], []
        for k, (start, stop) in enumerate(cloths.ranges):
            index = np.arange(start, stop)-cloths.start
            x = q[index]
            centres, gap = [int(np.argmax(x[:, 2]))], np.full(len(x), np.inf)
            while True:  # farthest-point centres until every vertex is within half a radius of one
                gap = np.minimum(gap, np.linalg.norm(x-x[centres[-1]], axis=1))
                if gap.max() <= cluster_m/2:
                    break
                centres.append(int(np.argmax(gap)))
            for centre in centres:
                member = index[np.linalg.norm(x-x[centre], axis=1) <= cluster_m]
                m = mass[member]
                particles += member.tolist()
                cluster += [len(garment)]*len(member)
                rest.append(q[member]-(m[:, None]*q[member]).sum(0)/m.sum())
                garment.append(k)
        device, n = model.device, len(garment)
        self.particles = wp.array(particles, dtype=wp.int32, device=device)
        self.cluster = wp.array(cluster, dtype=wp.int32, device=device)
        self.garment = wp.array(garment, dtype=wp.int32, device=device)
        self.rest = wp.array(np.concatenate(rest), dtype=wp.vec3, device=device)
        self.active = wp.zeros(len(cloths.ranges), dtype=wp.int32, device=device)
        self.msum, self.xsum = wp.zeros(n, dtype=float, device=device), wp.zeros(n, dtype=wp.vec3, device=device)
        self.asum, self.rotation = (wp.zeros(n, dtype=wp.mat33, device=device) for _ in range(2))
        self.centre = wp.zeros(n, dtype=wp.vec3, device=device)
        self.goal = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
        self.count = wp.zeros(model.particle_count, dtype=float, device=device)
        self.push = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)  # contact normals per particle
        self.touches = wp.zeros(model.particle_count, dtype=float, device=device)
        self.each = int(getattr(cloths, 'shape_each_contact', True))
        self.normals = wp.zeros(model.particle_count*SHAPE_CONTACT_NORMALS, dtype=wp.vec3, device=device)
        self.slots = wp.zeros(model.particle_count, dtype=wp.int32, device=device)
        self.relax_s, self.clusters = float(relax_s), n

    def set_active(self, garment, value):
        flags = self.active.numpy()
        flags[garment] = int(value)
        self.active.assign(flags)

    def apply(self, model, state, dt, contacts=None):
        """One pull (class docstring); with `contacts` (the cloth contacts at this state) it is contact-aware
        (_shape_pull)."""
        if self.relax_s <= 0:
            return
        for array in (self.msum, self.xsum, self.asum, self.goal, self.count, self.push, self.touches, self.slots):
            array.zero_()
        if contacts is not None:
            wp.launch(_contact_push, dim=contacts.soft_contact_max, device=self.particles.device,
                      inputs=[contacts.soft_contact_count, contacts.soft_contact_indices, contacts.soft_contact_barycentric,
                              contacts.soft_contact_normal, self.push, self.touches, self.normals, self.slots,
                              SHAPE_CONTACT_NORMALS])
        n, device = len(self.particles), self.particles.device
        members = [self.particles, self.cluster, self.garment, self.active, self.rest]
        wp.launch(_shape_sums, dim=n, device=device,
                  inputs=members+[model.particle_mass, state.particle_q, self.msum, self.xsum, self.asum])
        wp.launch(_shape_fit, dim=self.clusters, device=device,
                  inputs=[self.garment, self.active, self.msum, self.xsum, self.asum, self.centre, self.rotation])
        wp.launch(_shape_goals, dim=n, device=device, inputs=members+[self.centre, self.rotation, self.goal, self.count])
        wp.launch(_shape_pull, dim=model.particle_count, device=device,
                  inputs=[self.goal, self.count, model.particle_flags, float(1.-np.exp(-dt/self.relax_s)), float(dt),
                          self.push, self.touches, self.normals, self.slots, SHAPE_CONTACT_NORMALS, self.each,
                          state.particle_q, state.particle_qd])


class HandFeedback:
    """Two-way hand-cloth contact at the fingers (without it the policies' grasps slip because the
    fabric never stopped the fingers; with one-way coupling they closed as on air and squeezed it out of the pinch).

    After each cloth step the contact forces VBD applied between the garments and the hand links (penalty and friction,
    Newton's own coupling harvest, the VBD contact model at the step's end) are summed per hand body as a wrench. Along
    each finger's coupled flexion coordinate that wrench gives the cloth's torque on the finger, applied (control.joint_f)
    as an inelastic contact: at most the torque that stops the finger within the step, and never pushing it open
    (`finger_torques`). That is how the RH56DFX behaves: a finger closes while its motor out-pulls the fabric, stalls
    where the fabric resists as much as the motor gives (squeezing it with the motor's force), and its lead screw
    self-locks against being pushed back. The wrench itself is not applied to the bodies: the cloth is far stiffer in
    contact (25-50 kN/m per particle) than a 5 ms explicit exchange can carry (with it:
    41 N to 116 kN on a thumb link within 30 ms, then a MuJoCo constraint overflow or a fall); what it leaves
    out is the garment's weight and drag on the palm (0.25 kg), which the robot carried before as well."""

    ACTUATED = ('thumb_yaw', 'thumb_pitch', 'index', 'middle', 'ring', 'pinky')

    def __init__(self, model, soft):
        import mujoco
        from humanoid_newton.runtime.project_catalog import asset_file
        self.model, self.soft = model, soft
        labels = list(model.body_label)
        n = model.body_count
        self.hand = np.array([i for i, label in enumerate(labels) if is_robot(label) and '_hand_' in label])
        index = np.full(n, -1, np.int64)
        index[self.hand] = self.hand  # body -> its slot in the wrench array (hand bodies), -1: no feedback
        self.slot = wp.array(index.astype(np.int32), dtype=int, device=model.device)
        self.wrench = wp.zeros(n, dtype=wp.spatial_vector, device=model.device)
        # finger chains: per actuated joint, its coupled joints (MJCF joint equalities q_k = ratio * q_actuated)
        mj = mujoco.MjModel.from_xml_path(str(asset_file('robot:g1', 'inspire_controller_mjcf')))
        ratio = {}
        for e in range(mj.neq):
            if mj.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and mj.eq_obj2id[e] >= 0:
                ratio[mj.joint(mj.eq_obj1id[e]).name] = (mj.joint(mj.eq_obj2id[e]).name, float(mj.eq_data[e][1]))
        joint_label = list(model.joint_label)
        find = lambda name: [j for j, label in enumerate(joint_label) if is_robot(label) and label.endswith('/'+name)]
        qd_start, armature = model.joint_qd_start.numpy(), model.joint_armature.numpy()
        child, parent = model.joint_child.numpy(), model.joint_parent.numpy()
        up = {int(c): int(p) for c, p in zip(child, parent)}

        def below(body):  # the body and every body under it
            out = []
            for b in self.hand:
                k = int(b)
                while k >= 0 and k != body:
                    k = up.get(k, -1)
                if k == body:
                    out.append(int(b))
            return out

        x_c, axis = model.joint_X_c.numpy(), model.joint_axis.numpy()
        self.chains = []  # (actuated joint name, [(dof, ratio, armature, child body, X_c, axis, bodies below)])
        for side in ('left', 'right'):
            for stem in self.ACTUATED:
                name = f'{side}_hand_{stem}_joint'
                members = [(name, 1.)]+[(k, r) for k, (a, r) in ratio.items() if a == name]
                chain = []
                for joint_name, r in members:
                    (j,) = find(joint_name)
                    dof = int(qd_start[j])
                    chain.append((dof, r, float(armature[dof]), int(child[j]), x_c[j].astype(float),
                                  axis[dof].astype(float), below(int(child[j]))))
                self.chains.append((name, chain))
        self.hand_dofs = np.array(sorted(dof for _, chain in self.chains for dof, *_ in chain))
        self.active = False
        self.last = {}  # actuated joint -> (cloth torque, applied torque) of the latest finger_torques (diagnostics)
        self.peak = (0., -1)  # largest cloth force on one hand body (N) and that body, latest finger_torques
        print(f'Cloth hand feedback: {len(self.hand)} hand bodies, {len(self.chains)} finger chains '
              f'({len(self.hand_dofs)} dofs)', flush=True)

    def harvest(self, state_in, state_out, contacts, dt):
        """Cloth contact wrench per hand body from the cloth step just taken (state_in -> state_out)."""
        from newton._src.solvers.vbd.vbd_coupling_kernels import (
            _harvest_vbd_body_particle_contact_forces_on_proxy_bodies_kernel as harvest)
        soft, model = self.soft, self.model
        self.wrench.zero_()
        wp.launch(harvest, dim=contacts.soft_contact_max, device=model.device, inputs=[
            float(dt), self.slot, state_out.particle_q, soft.particle_q_prev, model.particle_radius,
            state_out.body_q, state_in.body_q, state_out.body_qd, model.body_com, float(soft.friction_epsilon),
            soft.body_particle_contact_penalty_k, soft.body_particle_contact_material_kd,
            soft.body_particle_contact_material_mu, contacts.soft_contact_count, contacts.soft_contact_indices,
            contacts.soft_contact_barycentric, contacts.soft_contact_shape, contacts.soft_contact_body_pos,
            contacts.soft_contact_body_vel, contacts.soft_contact_normal, model.shape_margin, model.shape_body,
            self.wrench])

    def finger_torques(self, state, torques, dt):
        """joint_f per hand dof: the cloth's torque on each finger's coupled flexion coordinate as the inelastic,
        self-locking contact of the class docstring, shared over the coordinate's dofs so the joint coupling carries
        none of it. `torques`: the motor torque per actuated joint name (after the motor's limit). Returns (dofs,
        values)."""
        w = self.wrench.numpy().astype(float)
        out = np.zeros(len(self.hand_dofs))
        self.last = {}
        force = np.linalg.norm(w[self.hand, :3], axis=1)
        self.peak = (float(force.max()), int(self.hand[force.argmax()])) if len(force) else (0., -1)
        if not self.active or not np.any(w[self.hand]):
            return self.hand_dofs, out
        body_q, qd = state.body_q.numpy().astype(float), state.joint_qd.numpy().astype(float)
        com = self.model.body_com.numpy().astype(float)
        rot = {int(b): Rotation.from_quat(body_q[b, 3:7]) for b in self.hand}
        centre = {b: r.apply(com[b])+body_q[b, :3] for b, r in rot.items()}
        position = {dof: k for k, dof in enumerate(self.hand_dofs)}
        for name, chain in self.chains:
            raw = []
            for dof, r, arm, body, x_c, axis, bodies in chain:
                frame = rot[body]*Rotation.from_quat(x_c[3:7])
                p, a = rot[body].apply(x_c[:3])+body_q[body, :3], frame.apply(axis)
                raw.append(sum(float(a@(w[b, 3:]+np.cross(centre[b]-p, w[b, :3]))) for b in bodies))
            ratios = np.array([r for _, r, *_ in chain])
            arms = np.array([arm for _, _, arm, *_ in chain])
            inertia = float(ratios**2@arms)
            cloth = float(ratios@raw)
            v_free = qd[chain[0][0]]+dt*torques.get(name, 0.)/inertia  # the finger's speed after the step without cloth
            applied = 0.
            if cloth*v_free < 0:  # the cloth resists the motion: at most stop it, never reverse it
                applied = np.sign(cloth)*min(abs(cloth), abs(v_free)*inertia/dt)
            self.last[name] = (cloth, applied)
            share = applied*ratios*arms/inertia  # per dof, so the joint coupling carries none of it
            for (dof, *_), value in zip(chain, share):
                out[position[dof]] = value
        return self.hand_dofs, out


class ClothSolver:
    """MuJoCo steps every rigid body on the full model (native order, as SONIC requires); VBD then moves the
    garments against the bodies' new poses. One-way coupling, as Newton's robot-cloth example
    (example_cloth_franka): the 0.25 kg garment does not push back on the hand."""

    def __init__(self, model, cloths, rigid_kwargs, *, iterations=None, coupling_iterations=None, hand_margin_m=None,
                 soft_substeps=None, coupling=None, hand_feedback=None, proxy_bodies=None):
        # The runtime passes its sofa-seat iteration counts and the soft volumes' hand margin (engine/manager.py),
        # and the tetrahedral volumes' substeps, coupling, hand feedback
        # and proxy bodies; the garments use their own (ClothSet), so none of them changes the cloth.
        import newton
        (cloths,) = cloths if isinstance(cloths, list) else (cloths,)
        if cloths.stop-cloths.start != model.particle_count:
            raise RuntimeError('Garment particle coverage is incomplete')
        cfg = cloths.cfg
        model.soft_contact_ke, model.soft_contact_kd = float(cfg['contact_stiffness']), float(cfg['contact_damping'])
        model.soft_contact_mu, model.soft_contact_margin = cloths.friction, .008
        self.model, self.cloths = model, cloths
        self.forward_contacts = not rigid_kwargs.get('use_mujoco_contacts', True)
        self.rigid = newton.solvers.SolverMuJoCo(model, **rigid_kwargs)
        if cloths.hand_cloth_mu is not None:  # after MuJoCo's conversion: cloth contact only
            self._hand_cloth(model, cloths)
        if cloths.hand_shell_mu is not None:  # after MuJoCo's conversion: cloth contact only
            self._hand_shells(model, cloths)
        if cloths.hand_contact_radius_m is not None:
            self._hand_contact_radius(model, cloths)
        self.soft = _cloth_vbd(model, cloths)
        self.feedback = HandFeedback(model, self.soft) if cloths.hand_feedback else None
        self._feedback_written = False
        self._sub = model.state() if cloths.substeps > 1 else None  # the substeps' other buffer
        self.pipeline = _cloth_pipeline(model, cloths)
        self.cloth_contacts = self.pipeline.contacts()
        labels = list(model.body_label)
        find = lambda name: [i for i, label in enumerate(labels) if is_robot(label) and label.endswith('/'+name)]
        self.hands = {side: {part: find(f'{side}_hand_{part}') for part in
                             ('base_link', 'thumb_distal', 'index_intermediate', 'middle_intermediate')}
                      for side in ('left', 'right')}
        self.hand_bodies = sorted({i for side in self.hands.values() for ids in side.values() for i in ids})
        # shape -> side*len(HAND_PARTS) + part for hand links, -1 otherwise
        self.shape_part = np.full(model.shape_count, -1)
        for i, body in enumerate(model.shape_body.numpy()):
            label = labels[body] if body >= 0 else ''
            for side_index, side in enumerate(('left', 'right')):
                for part_index, part in enumerate(HAND_PARTS):
                    if is_robot(label) and f'/{side}_hand_{part}' in label:
                        self.shape_part[i] = side_index*len(HAND_PARTS)+part_index
        self.hook = HookSupport(model, cloths)
        self.tube_edges = None  # tube_edge_clear: the garments' edges (_stretch_edges_of) and the push buffers
        if getattr(cloths, 'tube_edge_clear', False) and cloths.stand_capsules:
            edges = _stretch_edges_of(model, cloths)['edges']
            pairs, tris = edges.numpy(), model.tri_indices.numpy().reshape(-1, 3)
            owner = np.full(model.particle_count, -1, np.int32)
            for k, (a, b) in enumerate(cloths.ranges):
                owner[a-cloths.start:b-cloths.start] = k
            near_top = np.zeros(model.particle_count, bool)  # each garment's hook-carried top and its one-ring
            pins = np.concatenate([np.asarray(p, int)-cloths.start for p in hook_tops(cloths)])
            near_top[pins] = True
            near_top[np.unique(tris[near_top[tris].any(1)])] = True
            tubes = stand_capsules(cloths)  # the stand's tubes, then the garments' hooks (owned by their garment)
            hooks = [(np.asarray(h['start'], float), np.asarray(h['end'], float), float(h['radius_m']))
                     for h in cloths.hooks]
            arr = lambda v, t: wp.array(np.asarray(v), dtype=t, device=model.device)
            self.tube_edges = dict(edges=edges, garment=arr(owner[pairs[:, 0]], wp.int32),
                                   collar=arr((near_top[pairs[:, 0]] & near_top[pairs[:, 1]]).astype(np.int32), wp.int32),
                                   a=arr([t[0] for t in tubes+hooks], wp.vec3), b=arr([t[1] for t in tubes+hooks], wp.vec3),
                                   r=arr([t[2]+float(getattr(cloths, 'tube_clear_extra_m', 0.)) for t in tubes]+[t[2] for t in hooks], float),
                                   owner=arr([-1]*len(tubes)+list(range(len(hooks))), wp.int32),
                                   delta=wp.zeros(model.particle_count, dtype=wp.vec3, device=model.device),
                                   count=wp.zeros(model.particle_count, dtype=float, device=model.device))
        self.hand_planes = self._hand_planes(model) if cloths.hand_depenetrate else None
        self.hand_axes = (self._hand_axes(model, bool(getattr(cloths, 'depenetrate_skeleton', False)))
                           if cloths.hand_depenetrate and cloths.depenetrate_faces else None)
        # props the garments touch: a frozen garment is not simulated, so one of them moving (pushed by the robot)
        # would pass through it; their poses when it froze (prop_motion_wake)
        self.props = {name: ids[0] for name in (STAND, HAMPER)
                      if len(ids := [i for i, label in enumerate(labels) if f'/objects/{name}/' in label+'/']) == 1}
        self.frozen_props = [None]*len(cloths.garments)
        self.bag_rim = None  # bag_edge_rim: the garments' edges, the fitted bag outline and the hamper body's build pose
        if getattr(cloths, 'bag_edge_rim', False) and HAMPER in self.props:
            import json
            from humanoid_newton.runtime.project_catalog import asset_file
            fit = json.loads((asset_file(HAMPER_ASSET, 'newton_usd').parent/'collision_fit.json').read_text())
            angles, levels, radii = (np.asarray(fit[k], float) for k in ('angles', 'z_levels', 'radii'))
            order = np.argsort(angles)
            body = self.props[HAMPER]
            build = model.body_q.numpy()[body]
            device = model.device
            self.bag_rim = dict(
                edges=_stretch_edges_of(model, cloths)['edges'],
                angles=wp.array(np.r_[angles[order], angles[order][0]+2*np.pi], dtype=float, device=device),
                radii=wp.array(np.c_[radii[:, order], radii[:, order][:, :1]], dtype=float, device=device),
                levels=wp.array(levels, dtype=float, device=device), wall=float(cloths.bag_wall_m),
                top=float(levels[-1]+.005),  # bag_walls' top boxes reach their overlap above the top level
                clear=.5*float(cloths.cfg['particle_radius_m']),
                centre=wp.vec3(*map(float, cloths.hamper['centre'])), yaw=float(np.radians(cloths.hamper['yaw_deg'])),
                body=int(body), build_inv=wp.transform_inverse(wp.transform(wp.vec3(*map(float, build[:3])),
                                                                            wp.quat(*map(float, build[3:7])))),
                delta=wp.zeros(model.particle_count, dtype=wp.vec3, device=device),
                count=wp.zeros(model.particle_count, dtype=float, device=device))
        self.shape = ShapeKeeper(model, cloths, cloths.shape_relax_s, cloths.shape_cluster_m)
        self.contact_log = []  # hand-cloth contacts per check while a garment is hanging or free (diagnostics)
        # index and middle finger joints per hand: (joint_q index, upper limit), for the hold's closure gate
        q_start, qd_start, upper = (model.joint_q_start.numpy(), model.joint_qd_start.numpy(),
                                    model.joint_limit_upper.numpy())
        self.fingers = {side: [(int(q_start[j]), float(upper[qd_start[j]])) for j, label in enumerate(model.joint_label)
                               if is_robot(label) and label.endswith((f'{side}_hand_index_joint', f'{side}_hand_middle_joint'))]
                        for side in ('left', 'right')}
        self.states = [FROZEN]*len(cloths.garments)
        self.held = [0]*len(cloths.garments)  # consecutive checks with thumb/palm-finger opposition
        # grip pin: per particle the palm body it follows (-1: none), its place in that frame and its last position
        self.pin_body = wp.full(model.particle_count, -1, dtype=wp.int32, device=model.device)
        self.pin_local = wp.zeros(model.particle_count, dtype=wp.vec3, device=model.device)
        self.pin_previous = wp.zeros(model.particle_count, dtype=wp.vec3, device=model.device)
        self.lra_anchor = wp.full(model.particle_count, -1, dtype=wp.int32, device=model.device)  # ClothSet.lra
        self.lra_geo = wp.zeros(model.particle_count, dtype=float, device=model.device)
        self._lra_graph = None
        self.grip, self.grip_events = {}, []  # garment -> (side, pinned particles); pin and release log
        self.command_closure = {}  # side -> commanded index/middle closure, from a caller whose fingers rest on a stop
        self.events, self.steps, self.graphs = [], 0, {}
        flags = model.shape_flags.numpy()
        touching = sum(1 for i, label in enumerate(model.shape_label)
                       if is_robot(label) and '_hand_' in label and flags[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES))
        print(f'Cloth: {len(cloths.garments)} garments, {model.particle_count} particles (coarse), '
              f'{touching} hand shapes in cloth contact, {len(self.hand_bodies)} hand bodies watched; per physics step '
              f'{cloths.iterations} VBD iterations, self contact {cloths.self_contact}, friction {cloths.friction}; '
              f'contact pairs {len(self.pipeline.soft_rigid_contact_pairs)} particle, '
              f'{len(self.pipeline.soft_edge_rigid_pairs)} edge, {len(self.pipeline.soft_face_rigid_pairs)} face',
              flush=True)

    def __getattr__(self, name):
        rigid = self.__dict__.get('rigid')
        if rigid is None:
            raise AttributeError(name)
        return getattr(rigid, name)

    @staticmethod
    def _hand_parts(model):
        """Hand collision shapes split by the controller MJCF's meshes: (finger shells, rubber parts, palm and other
        hand shapes, skipped bodies). The MJCF gives each INSPIRE finger link its hard shell mesh and the black rubber
        parts (inspire_*_rubber_N, *_pad, *_tip) as separate collision meshes, in order."""
        import mujoco
        import newton
        from humanoid_newton.runtime.project_catalog import asset_file
        mj = mujoco.MjModel.from_xml_path(str(asset_file('robot:g1', 'inspire_controller_mjcf')))
        meshes = {}  # hand body -> collision mesh names in MJCF order
        for g in range(mj.ngeom):
            body = mj.body(mj.geom_bodyid[g]).name
            if '_hand_' in body and (mj.geom_contype[g] or mj.geom_conaffinity[g]) and mj.geom_dataid[g] >= 0:
                meshes.setdefault(body, []).append(mj.mesh(mj.geom_dataid[g]).name)
        flags, shape_body, body_labels = model.shape_flags.numpy(), model.shape_body.numpy(), list(model.body_label)
        collide = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        shells, rubber, other, skipped = [], [], [], []
        for body, names in meshes.items():
            ids = [b for b, label in enumerate(body_labels) if is_robot(label) and label.endswith('/'+body)]
            if not ids:
                continue
            shapes = [int(i) for i in np.flatnonzero(shape_body == ids[0]) if flags[i] & collide]
            if len(shapes) != len(names):
                skipped.append(f'{body} ({len(shapes)} shapes, {len(names)} meshes)')
                continue
            for i, name in zip(shapes, names):
                (rubber if any(k in name for k in ('rubber', '_pad', '_tip')) else
                 other if 'base' in body else shells).append(i)
        return shells, rubber, other, skipped

    def _hand_shells(self, model, cloths):
        """Cloth friction per INSPIRE hand part. The controller MJCF gives each finger link its hard shell mesh and
        the black rubber parts (inspire_*_rubber_N, *_pad, *_tip: the palm-side pads and the tips) as separate
        collision meshes; with one hand-cloth friction (1.0) the whole hand acts as rubber. VBD mixes
        sqrt(soft_contact_mu * shape_material_mu): the shells get hand_shell_mu effective, rubber and the palm (convex
        pieces without that split) stay at the hand-cloth friction. (The garment staying on the opened hand after the
        expert's release was not rarer at 0.3, 4 of 6 runs, gx17: it is caught between the parallel fingers.)"""
        shells, rubber, _, skipped = self._hand_parts(model)
        mu = model.shape_material_mu.numpy()
        mu[shells] = cloths.hand_shell_mu**2/cloths.friction
        shells, rubber = len(shells), len(rubber)
        model.shape_material_mu.assign(mu)
        print(f'Cloth friction: {shells} hand shell shapes at {cloths.hand_shell_mu}, {rubber} rubber shapes at '
              f'{cloths.friction}' + (f'; skipped {", ".join(skipped)}' if skipped else ''), flush=True)

    @staticmethod
    def _hand_planes(model):
        """Face planes (n, d: n.x + d <= 0 inside, body frame) of every hand shape the cloth meets, for
        _hand_depenetrate: (planes, first plane per shape + end, body per shape), or None without hand shapes."""
        import newton
        from scipy.spatial import ConvexHull
        flags, shape_body = model.shape_flags.numpy(), model.shape_body.numpy()
        xf, scale = model.shape_transform.numpy(), model.shape_scale.numpy()
        planes, start, bodies = [], [0], []
        for i, label in enumerate(model.shape_label):
            source = model.shape_source[i]
            if (not is_robot(label) or '_hand_' not in label or not flags[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES)
                    or shape_body[i] < 0 or source is None or not hasattr(source, 'vertices')):
                continue
            v = Rotation.from_quat(xf[i, 3:7]).apply(np.asarray(source.vertices, float)*scale[i])+xf[i, :3]
            eq = ConvexHull(v).equations
            if len(eq) > 200:  # hand_hull_contain's polytopes: a facet's triangles share one plane
                eq = np.unique(np.round(eq, 6), axis=0)
            planes.extend(eq)
            start.append(len(planes))
            bodies.append(int(shape_body[i]))
        if not bodies:
            return None
        device = model.device
        print(f'Cloth: {len(bodies)} hand hulls ({len(planes)} faces) keep cloth particles out', flush=True)
        return (wp.array(np.asarray(planes, np.float32), dtype=wp.vec4, device=device),
                wp.array(np.asarray(start, np.int32), dtype=wp.int32, device=device),
                wp.array(np.asarray(bodies, np.int32), dtype=wp.int32, device=device))

    @staticmethod
    def _hand_axes(model, skeleton=False):
        """For _face_depenetrate: the cloth triangles, and per hand shape the cloth meets its principal axis over 90 % of
        its extent and its convex hull's vertices (body frame)."""
        import newton
        from scipy.spatial import ConvexHull
        flags, shape_body = model.shape_flags.numpy(), model.shape_body.numpy()
        xf, scale = model.shape_transform.numpy(), model.shape_scale.numpy()
        seg_a, seg_b, verts, vstart, bodies = [], [], [], [0], []
        for i, label in enumerate(model.shape_label):
            source = model.shape_source[i]
            if (not is_robot(label) or '_hand_' not in label or not flags[i] & int(newton.ShapeFlags.COLLIDE_PARTICLES)
                    or shape_body[i] < 0 or source is None or not hasattr(source, 'vertices')):
                continue
            v = Rotation.from_quat(xf[i, 3:7]).apply(np.asarray(source.vertices, float)*scale[i])+xf[i, :3]
            hull = v[ConvexHull(v).vertices]
            c = hull.mean(0)
            axis = np.linalg.svd(hull-c)[2][0]
            extent = (hull-c)@axis
            seg_a.append(c+axis*extent.min()*.9)
            seg_b.append(c+axis*extent.max()*.9)
            verts.extend(hull)
            vstart.append(len(verts))
            bodies.append(int(shape_body[i]))
        if skeleton:  # ClothSet.depenetrate_skeleton (default off)
            bones = _skeleton_segments(model)
            for a_, b_, pts_, body_ in bones:
                seg_a.append(a_)
                seg_b.append(b_)
                verts.extend(pts_)
                vstart.append(len(verts))
                bodies.append(int(body_))
            print(f'Cloth: depenetrate_skeleton: {len(bones)} finger bone segments with the hull axes', flush=True)
        if not bodies:
            return None
        device = model.device
        tris = model.tri_indices.numpy().reshape(-1, 3).astype(np.int32)
        f32 = lambda a: wp.array(np.asarray(a, np.float32), dtype=wp.vec3, device=device)
        return dict(tris=wp.array(tris, dtype=wp.vec3i, device=device), seg_a=f32(seg_a), seg_b=f32(seg_b),
                    vstart=wp.array(np.asarray(vstart, np.int32), dtype=wp.int32, device=device), verts=f32(verts),
                    body=wp.array(np.asarray(bodies, np.int32), dtype=wp.int32, device=device),
                    delta=wp.zeros(model.particle_count, dtype=wp.vec3, device=device),
                    count=wp.zeros(model.particle_count, dtype=float, device=device))

    def _depenetrate(self, state, dt, start):
        """hand_depenetrate on `state` after a cloth step from `start`."""
        if self.hand_axes is not None:
            a = self.hand_axes
            wp.launch(_face_depenetrate, dim=a['tris'].shape[0], device=self.model.device,
                      inputs=[a['tris'], a['seg_a'], a['seg_b'], a['vstart'], a['verts'], a['body'], state.body_q,
                              start.body_q, self.model.particle_radius, self.model.particle_flags, state.particle_q,
                              start.particle_q, a['delta'], a['count']])
            if self.cloths.depenetrate_inelastic:  # only the velocity against the push goes (as the tube pass)
                wp.launch(_apply_push, dim=self.model.particle_count, device=self.model.device,
                          inputs=[a['delta'], a['count'], state.particle_q, state.particle_qd])
            else:
                wp.launch(_apply_delta, dim=self.model.particle_count, device=self.model.device,
                          inputs=[float(dt), a['delta'], a['count'], state.particle_q, state.particle_qd])
        if self.hand_planes is not None:
            wp.launch(_hand_depenetrate, dim=self.model.particle_count, device=self.model.device,
                      inputs=[*self.hand_planes, state.body_q, self.model.particle_radius, self.model.particle_flags,
                              float(dt), int(self.cloths.depenetrate_entry), start.body_q, start.particle_q,
                              state.particle_q, state.particle_qd, int(self.cloths.depenetrate_inelastic)])
        if self.hand_axes is not None and getattr(self.cloths, 'depenetrate_faces_after', False):
            a = self.hand_axes  # ClothSet.depenetrate_faces_after: the face pass last
            wp.launch(_face_depenetrate, dim=a['tris'].shape[0], device=self.model.device,
                      inputs=[a['tris'], a['seg_a'], a['seg_b'], a['vstart'], a['verts'], a['body'], state.body_q,
                              start.body_q, self.model.particle_radius, self.model.particle_flags, state.particle_q,
                              start.particle_q, a['delta'], a['count']])
            wp.launch(_apply_delta, dim=self.model.particle_count, device=self.model.device,
                      inputs=[float(dt), a['delta'], a['count'], state.particle_q, state.particle_qd])
        if self.tube_edges is not None:  # tube_edge_clear, TUBE_EDGE_ROUNDS Jacobi passes
            h, t = self.hook, self.tube_edges
            for _ in range(TUBE_EDGE_ROUNDS):
                wp.launch(_edge_off_tubes, dim=t['edges'].shape[0], device=self.model.device,
                          inputs=[t['edges'], t['garment'], t['collar'], h.hanging, t['a'], t['b'], t['r'], t['owner'],
                                  h.tube_clear, self.model.particle_flags, state.particle_q, state.body_q, h.body,
                                  h.build_inv, t['delta'], t['count']])
                wp.launch(_apply_push, dim=self.model.particle_count, device=self.model.device,
                          inputs=[t['delta'], t['count'], state.particle_q, state.particle_qd])
        if self.bag_rim is not None:  # bag_edge_rim
            b = self.bag_rim
            wp.launch(_edge_over_wall, dim=b['edges'].shape[0], device=self.model.device,
                      inputs=[b['edges'], b['angles'], b['radii'], b['levels'], b['wall'], b['top'], b['clear'],
                              b['centre'], b['yaw'], self.model.particle_flags, state.particle_q, state.body_q,
                              b['body'], b['build_inv'], b['delta'], b['count']])
            wp.launch(_apply_push, dim=self.model.particle_count, device=self.model.device,
                      inputs=[b['delta'], b['count'], state.particle_q, state.particle_qd])

    def _hand_cloth(self, model, cloths):
        """Hand-cloth friction alone: every hand collision shape (finger shells, rubber parts, palm)
        gets the shape friction that VBD's sqrt(soft_contact_mu * shape_material_mu) mixes to `hand_cloth_mu` against
        the cloth, while the stand, the bag and the floor keep the cloth friction's mix. Set after MuJoCo's conversion,
        so the hands' rigid contacts keep their friction."""
        shells, rubber, other, skipped = self._hand_parts(model)
        mu = model.shape_material_mu.numpy()
        before = sorted({round(float(mu[i]), 3) for i in shells+rubber+other})
        mu[shells+rubber+other] = cloths.hand_cloth_mu**2/cloths.friction
        model.shape_material_mu.assign(mu)
        print(f'Cloth friction: {len(shells+rubber+other)} hand shapes at {cloths.hand_cloth_mu} against the cloth '
              f'(shape mu {before} -> {cloths.hand_cloth_mu**2/cloths.friction:.3f}, cloth {cloths.friction})'
              + (f'; skipped {", ".join(skipped)}' if skipped else ''), flush=True)

    def _hand_contact_radius(self, model, cloths):
        """Cloth contact with the fingers' hard shells at `hand_contact_radius_m` from the cloth's mid-surface instead of
        the particle radius (2 mm: the coarse cloth 4 mm thick against the linen's 0.6 mm). The INSPIRE fingers stand
        about 3 mm apart: closing on the garment squeezed it into those gaps from both sides, and the opened hand held
        it there (the garment on the opened hand in a third of the releases). The rubber pads and tips, which pinch the
        garment, and the palm keep the particle radius (all hand shapes at 0.5 mm halved the pinch: the garment was
        lost in the carry). VBD's vertex and edge/face contacts both act at the particle radius plus the shape's
        margin: the shells' margin becomes the difference (after MuJoCo's conversion, so the rigid contacts are
        unchanged; the cloth pipeline is built after this)."""
        radius = float(cloths.cfg['particle_radius_m'])
        shells, rubber, other, skipped = self._hand_parts(model)
        body_labels, shape_body = list(model.body_label), model.shape_body.numpy()
        finger = lambda i: any(f'_hand_{f}_' in body_labels[shape_body[i]] for f in ('index', 'middle', 'ring', 'pinky'))
        chosen = {'shells': shells, 'fingers': [i for i in shells+rubber if finger(i)],
                  'all': shells+rubber+other}[cloths.hand_contact_parts]
        margin = model.shape_margin.numpy()
        before = sorted({round(float(margin[i]), 5) for i in chosen})
        margin[chosen] = cloths.hand_contact_radius_m-radius
        model.shape_margin.assign(margin)
        print(f'Cloth-hand contact at {cloths.hand_contact_radius_m*1000:.2f} mm on {len(chosen)} {cloths.hand_contact_parts} '
              f'shapes (margin {before} -> {cloths.hand_contact_radius_m-radius:+.4f} m); the other hand shapes keep the '
              f'particle radius {radius*1000:.1f} mm' + (f'; skipped {", ".join(skipped)}' if skipped else ''), flush=True)

    def set_state(self, garment, state, time_s=None):
        """frozen: no particle simulated; hanging: all, the top on the hook (HookSupport); free: all, off the stand."""
        import newton
        flags = self.model.particle_flags.numpy()
        start, stop = (r-self.cloths.start for r in self.cloths.ranges[garment])
        active = int(newton.ParticleFlags.ACTIVE)
        if state == FROZEN:
            flags[start:stop] &= ~active
            self.frozen_props[garment] = None  # the props' poses are taken at the next check
        else:
            flags[start:stop] |= active
        self.hook.set_hanging(garment, state == HANGING)
        stretch = getattr(self.soft, 'stretch', None)
        if stretch is not None:  # the stretch limit acts on a garment off the hook only (ClothSet.stretch_limit)
            hanging = stretch['hanging'].numpy()
            if self.cloths.stretch_hanging:  # hanging too, with the hook tops held (ClothSet.stretch_hanging)
                hanging[start:stop] = int(state == FROZEN)
                fixed = stretch['fixed'].numpy()
                fixed[np.asarray(hook_tops(self.cloths)[garment], int)-self.cloths.start] = int(
                    state != FREE and not self.cloths.stretch_hanging_tops)
                stretch['fixed'].assign(fixed)
            else:
                hanging[start:stop] = int(state != FREE)
            stretch['hanging'].assign(hanging)
        self.shape.set_active(garment, state != FROZEN)
        if self.feedback is not None:
            self.feedback.active = any(s != FROZEN for k, s in enumerate(self.states) if k != garment) or state != FROZEN
            if not self.feedback.active:
                self.feedback.wrench.zero_()
        self.model.particle_flags.assign(flags)  # VBD reads the flags every step (as ClothesSimulation.set_pinned)
        if state == FREE and self.cloths.relax_top_free:
            # The package stiffens the top band 12x with a rest shape folded over the branch (physics_config notes),
            # which holds the gathered fold on the hook; off the hook linen bends as its body. (Held by the hand the
            # garment's top still stands 8-18 cm above the fist on the body's rest shape; the garment staying on the
            # opened hand after the release was as frequent with it, 2-3 of 6, gx16.)
            first, props, rest = self.cloths.body_bending[garment]
            bending, angles = self.model.edge_bending_properties.numpy(), self.model.edge_rest_angle.numpy()
            bending[first:first+len(props)], angles[first:first+len(rest)] = props, rest
            self.model.edge_bending_properties.assign(bending)
            self.model.edge_rest_angle.assign(angles)
            print(f'Cloth {self.cloths.garments[garment].name}: top band bending back to the body\'s ({len(props)} edges)',
                  flush=True)
        self.graphs.clear()
        self.states[garment] = state
        self.events.append({'time_s': time_s, 'garment': self.cloths.garments[garment].name, 'state': state})
        print(f'Cloth {self.cloths.garments[garment].name}: {state}' + (f' at {time_s:.2f} s' if time_s is not None else ''),
              flush=True)

    def _enclosed(self, time_s, joint_q):
        """Garments in cloth contact (latest detection, within the pipeline margin) with the thumb or the palm and a
        finger of one hand whose mean contact normals are at least `pinch_opposition_deg` apart."""
        contacts = self.cloth_contacts
        count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
        part = self.shape_part[contacts.soft_contact_shape.numpy()[:count]]
        hand = part >= 0
        if not hand.any():
            return set()
        part = part[hand]
        particle = contacts.soft_contact_indices.numpy()[:count, 0][hand]  # a particle of the touched vertex/edge/face
        normal = contacts.soft_contact_normal.numpy()[:count][hand]
        garment = np.searchsorted([b-self.cloths.start for _, b in self.cloths.ranges], particle, side='right')
        out = {}  # garment -> the holding side
        for k in np.unique(garment):
            for side_index, side in enumerate(('left', 'right')):
                means = {}
                for part_index, name in enumerate(HAND_PARTS):
                    n = normal[(garment == k) & (part == side_index*len(HAND_PARTS)+part_index)].sum(0)
                    if np.linalg.norm(n) > 0:
                        means[name] = n/np.linalg.norm(n)
                if not means:
                    continue
                angle = max((np.degrees(np.arccos(np.clip(np.dot(means[a], means[b]), -1, 1)))
                             for a in means if a in ('thumb', 'base_link')
                             for b in means if b not in ('thumb', 'base_link')), default=0.)
                closure = float(np.mean([joint_q[i]/top for i, top in self.fingers[side]])) if self.fingers[side] else 0.
                self.contact_log.append({'time_s': round(float(time_s), 3), 'garment': self.cloths.garments[k].name,
                                         'hand': side, 'parts': sorted(means), 'max_angle_deg': round(float(angle), 1),
                                         'closure': round(closure, 2)})
                if angle >= self.cloths.pinch_opposition_deg and closure >= self.cloths.hold_closure:
                    out.setdefault(int(k), side)
        return out

    def hand_forces(self, state, side='right', pinched=False):
        """Cloth contact force (N) on each part of one hand (HAND_PARTS): the penalty VBD applies, each contact's stiffness
        (VBD's mean of the model's soft contact stiffness and the shape's material stiffness) times its depth, summed over
        the latest contacts (vertex, edge and face records) at the state's body and garment poses. With one-way coupling
        the cloth does not push the fingers back: a finger squeezing it against the thumb or the palm meets as much force
        as its depth gives, so the value bounds the squeeze, it is not the INSPIRE's measured force. The force feedback of a closure that
        stops each finger at a force limit, as the INSPIRE's force-limited grip does: with one-way coupling a position-
        driven finger closes through the cloth as if it were not there.
        With `pinched`, also the parts holding fabric against the other side of the hand (a particle in contact, depth
        > 0, with that part and with a part across: the thumb or the palm against a finger, or the reverse): (forces,
        set of parts)."""
        contacts, model = self.cloth_contacts, self.model
        out = dict.fromkeys(HAND_PARTS, 0.)
        empty = (out, set()) if pinched else out
        count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
        if not count:
            return empty
        shape = contacts.soft_contact_shape.numpy()[:count]
        part = self.shape_part[shape]-('left', 'right').index(side)*len(HAND_PARTS)
        keep = (part >= 0) & (part < len(HAND_PARTS)) & (self.shape_part[shape] >= 0)
        if not keep.any():
            return empty
        shape, part = shape[keep], part[keep]
        idx = contacts.soft_contact_indices.numpy()[:count][keep]
        weights = np.where(idx >= 0, contacts.soft_contact_barycentric.numpy()[:count][keep], 0.)
        weights[weights.sum(1) <= 0, 0] = 1.  # particle records
        q, radius = state.particle_q.numpy().astype(float), model.particle_radius.numpy()
        x = (q[np.maximum(idx, 0)]*weights[..., None]).sum(1)
        r = np.where(idx >= 0, radius[np.maximum(idx, 0)], 0.).max(1)
        body_q = state.body_q.numpy().astype(float)[model.shape_body.numpy()[shape]]
        bx = Rotation.from_quat(body_q[:, 3:]).apply(contacts.soft_contact_body_pos.numpy()[:count][keep])+body_q[:, :3]
        depth = r+model.shape_margin.numpy()[shape]-((x-bx)*contacts.soft_contact_normal.numpy()[:count][keep]).sum(1)
        ke = .5*(float(model.soft_contact_ke)+model.shape_material_ke.numpy()[shape])  # VBD's _average_contact_material
        force = ke*np.maximum(depth, 0.)
        for k, name in enumerate(HAND_PARTS):
            out[name] = float(force[part == k].sum())
        if not pinched:
            return out
        touching = {name: set(idx[(part == k) & (depth > 0)][weights[(part == k) & (depth > 0)] > 0].tolist())
                    for k, name in enumerate(HAND_PARTS)}
        thumb_side = touching['thumb'] | touching['base_link']
        finger_side = set().union(*(touching[name] for name in HAND_PARTS[1:5]))
        holding = {name for name in HAND_PARTS
                   if touching[name] & (finger_side if name in ('thumb', 'base_link') else thumb_side)}
        return out, holding

    def _pinched(self, garment, side):
        """Particles of `garment` in cloth contact (latest detection) with both the thumb side (thumb or palm) and the
        finger side of `side`'s hand."""
        contacts = self.cloth_contacts
        count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
        part = self.shape_part[contacts.soft_contact_shape.numpy()[:count]]
        particle = contacts.soft_contact_indices.numpy()[:count, 0]
        start, stop = (r-self.cloths.start for r in self.cloths.ranges[garment])
        base = ('left', 'right').index(side)*len(HAND_PARTS)
        mine = (particle >= start) & (particle < stop) & (part >= base) & (part < base+len(HAND_PARTS))
        names = np.array(HAND_PARTS)[part[mine]-base]
        thumb_side = np.isin(names, ('thumb', 'base_link'))
        return np.intersect1d(particle[mine][thumb_side], particle[mine][~thumb_side])

    def _pin_bodies(self, particles, side, palm):
        """grip_pin_nearest: per pinched particle the body of the hand shape it touches in the latest cloth contacts, a
        finger link (index..pinky) before the thumb or the palm; the palm when it has none."""
        contacts = self.cloth_contacts
        count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
        shape = contacts.soft_contact_shape.numpy()[:count]
        particle = contacts.soft_contact_indices.numpy()[:count, 0]
        part = self.shape_part[shape]
        base = ('left', 'right').index(side)*len(HAND_PARTS)
        shape_body = self.model.shape_body.numpy()
        names = np.array(HAND_PARTS)
        out = np.full(len(particles), palm, np.int32)
        for j, p_ in enumerate(particles):
            m_ = np.flatnonzero((particle == p_) & (part >= base) & (part < base+len(HAND_PARTS)))
            if not len(m_):
                continue
            finger_ = ~np.isin(names[part[m_]-base], ('thumb', 'base_link'))
            out[j] = int(shape_body[shape[m_[int(np.argmax(finger_))]]])
        print(f'Cloth grip pin: {int((out != palm).sum())} of {len(out)} pinned particles on finger/thumb links',
              flush=True)
        return out

    def _pin_clear(self, x, body_q, margin, quiet=False):
        """grip_pin_clear_m: positions `x` (world) moved out of every hand hull they are inside, by the hull's
        shallowest face to `margin` outside (three passes, for hulls that overlap)."""
        planes, start, body = (a.numpy().astype(float) if a.dtype != wp.int32 else a.numpy() for a in self.hand_planes)
        x = np.array(x, float)
        moved = 0
        for _ in range(3):
            any_ = False
            for h_ in range(len(body)):
                pose = body_q[int(body[h_])]
                rot = Rotation.from_quat(pose[3:7])
                local = rot.inv().apply(x-pose[:3])
                e = planes[int(start[h_]):int(start[h_+1])]
                d = local@e[:, :3].T+e[:, 3]
                i = np.argmax(d, axis=1)
                deepest = d[np.arange(len(x)), i]
                inside = deepest < 0.
                if inside.any():
                    local[inside] += e[i[inside], :3]*(margin-deepest[inside])[:, None]
                    x[inside] = rot.apply(local[inside])+pose[:3]
                    moved += int(inside.sum())
                    any_ = True
            if not any_:
                break
        if not quiet:
            print(f'Cloth grip pin: {moved} moves out of the hand hulls before the pin', flush=True)
        self._pin_moved = moved
        return x

    def _closure(self, side, joint_q):
        return float(np.mean([joint_q[i]/top for i, top in self.fingers[side]])) if self.fingers[side] else 0.

    def _thumb_free(self, side, until):
        """release_thumb_free_s: `side`'s thumb lets the cloth through until `until` (s): COLLIDE_PARTICLES off on its
        shapes, its hand_depenetrate hulls never inside, its face_depenetrate segments zero long; _thumb_restore puts
        them back."""
        import newton
        if getattr(self, '_thumb_saved', None) is not None:
            return
        labels = [str(l) for l in self.model.body_label]
        thumb = {b for b, l in enumerate(labels) if is_robot(l) and f'{side}_hand_thumb' in l.rsplit('/', 1)[-1]}
        flags, shape_body = self.model.shape_flags.numpy(), self.model.shape_body.numpy()
        collide = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        shapes = [i for i in range(len(shape_body)) if int(shape_body[i]) in thumb and flags[i] & collide]
        saved = dict(until=until, shapes=shapes)
        flags[shapes] &= ~collide
        self.model.shape_flags.assign(flags)
        if self.hand_planes is not None:
            planes, start, body = (a.numpy() for a in self.hand_planes)
            rows = [r for h, b in enumerate(body) if int(b) in thumb for r in range(int(start[h]), int(start[h+1]))]
            saved['planes'] = (rows, planes[rows].copy())
            planes[rows] = (0., 0., 0., 1.)
            self.hand_planes[0].assign(planes)
        if self.hand_axes is not None:
            a = self.hand_axes
            seg_a, seg_b, body = a['seg_a'].numpy(), a['seg_b'].numpy(), a['body'].numpy()
            rows = [i for i, b in enumerate(body) if int(b) in thumb]
            saved['segs'] = (rows, seg_b[rows].copy())
            seg_b[rows] = seg_a[rows]
            a['seg_b'].assign(seg_b)
        self._thumb_saved = saved
        print(f'Cloth: thumb of the {side} hand lets the cloth through until {until:.2f} s ({len(shapes)} shapes, '
              f'{len(saved.get("planes", ([], 0))[0])} hull faces, {len(saved.get("segs", ([], 0))[0])} segments)', flush=True)

    def _thumb_restore(self, time_s):
        import newton
        saved = getattr(self, '_thumb_saved', None)
        if saved is None or time_s < saved['until']:
            return
        flags = self.model.shape_flags.numpy()
        flags[saved['shapes']] |= int(newton.ShapeFlags.COLLIDE_PARTICLES)
        self.model.shape_flags.assign(flags)
        if 'planes' in saved:
            planes = self.hand_planes[0].numpy(); rows, old = saved['planes']; planes[rows] = old
            self.hand_planes[0].assign(planes)
        if 'segs' in saved:
            seg_b = self.hand_axes['seg_b'].numpy(); rows, old = saved['segs']; seg_b[rows] = old
            self.hand_axes['seg_b'].assign(seg_b)
        self._thumb_saved = None
        print(f'Cloth: thumb contact restored at {time_s:.2f} s', flush=True)

    def _faces_free(self, side, until):
        """release_faces_free_s: `side`'s hand _face_depenetrate segments zero long until `until` (s);
        _faces_free_restore puts them back."""
        if self.hand_axes is None or getattr(self, '_faces_saved', None) is not None:
            return
        labels = [str(l) for l in self.model.body_label]
        hand = {b for b, l in enumerate(labels) if is_robot(l) and l.rsplit('/', 1)[-1].startswith(f'{side}_hand')}
        a = self.hand_axes
        seg_a, seg_b, body = a['seg_a'].numpy(), a['seg_b'].numpy(), a['body'].numpy()
        rows = [i for i, b in enumerate(body) if int(b) in hand]
        self._faces_saved = dict(until=until, rows=rows, seg_b=seg_b[rows].copy())
        seg_b[rows] = seg_a[rows]
        a['seg_b'].assign(seg_b)
        print(f'Cloth: {side} hand face push off until {until:.2f} s ({len(rows)} segments)', flush=True)

    def _faces_free_restore(self, time_s):
        saved = getattr(self, '_faces_saved', None)
        if saved is None or time_s < saved['until']:
            return
        seg_b = self.hand_axes['seg_b'].numpy()
        seg_b[saved['rows']] = saved['seg_b']
        self.hand_axes['seg_b'].assign(seg_b)
        self._faces_saved = None
        print(f'Cloth: hand face push restored at {time_s:.2f} s', flush=True)

    def _hand_slip(self, side, until):
        """release_hand_mu_s: `side`'s hand shapes in cloth contact get the effective cloth friction
        release_hand_mu until `until` (s); _hand_slip_restore puts their own back."""
        import newton
        if getattr(self, '_slip_saved', None) is not None:
            return
        labels = [str(l) for l in self.model.body_label]
        hand = {b for b, l in enumerate(labels) if is_robot(l) and l.rsplit('/', 1)[-1].startswith(f'{side}_hand')}
        flags, shape_body = self.model.shape_flags.numpy(), self.model.shape_body.numpy()
        collide = int(newton.ShapeFlags.COLLIDE_PARTICLES)
        shapes = [i for i in range(len(shape_body)) if int(shape_body[i]) in hand and flags[i] & collide]
        mu = self.model.shape_material_mu.numpy()
        self._slip_saved = dict(until=until, shapes=shapes, mu=mu[shapes].copy())
        mu[shapes] = float(self.cloths.release_hand_mu)**2/max(float(self.cloths.friction), 1e-6)
        self.model.shape_material_mu.assign(mu)
        print(f'Cloth: {side} hand cloth friction {self.cloths.release_hand_mu} until {until:.2f} s '
              f'({len(shapes)} shapes)', flush=True)

    def _hand_slip_restore(self, time_s):
        saved = getattr(self, '_slip_saved', None)
        if saved is None or time_s < saved['until']:
            return
        mu = self.model.shape_material_mu.numpy()
        mu[saved['shapes']] = saved['mu']
        self.model.shape_material_mu.assign(mu)
        self._slip_saved = None
        print(f'Cloth: hand cloth friction restored at {time_s:.2f} s', flush=True)

    def _grip_update(self, state, time_s, enclosed, joint_q):
        """Grip pin (module docstring): pin at the confirmed hold, release when the hand opens."""
        self._hand_slip_restore(float(time_s))  # release_hand_mu_s (default off: nothing saved)
        self._faces_free_restore(float(time_s))  # release_faces_free_s (default off: nothing saved)
        self._thumb_restore(float(time_s))  # release_thumb_free_s (default off: nothing saved)
        changed = False
        flags = self.model.particle_flags.numpy()
        body, local = self.pin_body.numpy(), self.pin_local.numpy()
        q, body_q = state.particle_q.numpy(), state.body_q.numpy()
        active = 1  # newton.ParticleFlags.ACTIVE
        for k, (side, particles) in list(self.grip.items()):
            closure = self.command_closure.get(side, self._closure(side, joint_q))
            if closure < self.cloths.hold_closure:
                body[particles] = -1
                flags[particles] |= active
                del self.grip[k]
                changed = True
                self.grip_events.append(dict(time_s=round(float(time_s), 3), garment=self.cloths.garments[k].name,
                                             hand=side, event='release', closure=round(closure, 2)))
                if getattr(self, '_pin_recleared', 0):  # ClothSet.grip_pin_reclear
                    print(f'Cloth grip pin: {self._pin_recleared} pinned-particle moves out of the hand hulls during the '
                          f'hold', flush=True)
                    self._pin_recleared = 0
                if getattr(self.cloths, 'release_faces_free_s', 0.) > 0:  # ClothSet.release_faces_free_s
                    self._faces_free(side, float(time_s)+float(self.cloths.release_faces_free_s))
                if getattr(self.cloths, 'release_hand_mu_s', 0.) > 0:  # ClothSet.release_hand_mu_s
                    self._hand_slip(side, float(time_s)+float(self.cloths.release_hand_mu_s))
                if getattr(self.cloths, 'release_thumb_free_s', 0.) > 0:  # ClothSet.release_thumb_free_s
                    self._thumb_free(side, float(time_s)+float(self.cloths.release_thumb_free_s))
        for k, side in (enclosed or {}).items():  # _enclosed: an empty set without hand contact
            if k in self.grip or self.held[k] < self.cloths.hold_checks or self.states[k] == FROZEN:
                continue
            particles = self._pinched(k, side)
            self.grip_events.append(dict(time_s=round(float(time_s), 3), garment=self.cloths.garments[k].name,
                                         hand=side, event='pin', particles=int(len(particles))))
            if not len(particles):
                continue
            palm = self.hands[side]['base_link'][0]
            if getattr(self.cloths, 'grip_pin_clear_m', 0.) > 0 and self.hand_planes is not None:  # ClothSet.grip_pin_clear_m
                q[particles] = self._pin_clear(q[particles], body_q, float(self.cloths.grip_pin_clear_m))
            pins_ = (self._pin_bodies(particles, side, palm) if getattr(self.cloths, 'grip_pin_nearest', False)
                     else np.full(len(particles), palm, np.int32))  # ClothSet.grip_pin_nearest
            for b_ in np.unique(pins_):
                sel_ = np.asarray(particles)[pins_ == b_]
                pose = body_q[b_]
                rotation = Rotation.from_quat(pose[3:7])
                body[sel_] = b_
                local[sel_] = rotation.inv().apply(q[sel_]-pose[:3])
            flags[particles] &= ~active
            self.grip[k] = (side, particles)
            changed = True
        if getattr(self.cloths, 'grip_pin_reclear', False) and self.grip and self.hand_planes is not None:
            for k_, (side_, particles_) in self.grip.items():  # ClothSet.grip_pin_reclear
                x_ = self._pin_clear(q[particles_], body_q, float(getattr(self.cloths, 'grip_pin_clear_m', 0.) or .001),
                                     quiet=True)
                if self._pin_moved:
                    for b_ in np.unique(body[particles_]):
                        sel_ = np.asarray(particles_)[body[particles_] == b_]
                        pose_ = body_q[int(b_)]
                        local[sel_] = Rotation.from_quat(pose_[3:7]).inv().apply(x_[np.isin(particles_, sel_)]-pose_[:3])
                    q[particles_] = x_
                    self._pin_recleared = getattr(self, '_pin_recleared', 0)+self._pin_moved
                    self.pin_local.assign(local)  # values only: the captured graphs read these arrays
                    prev_ = self.pin_previous.numpy(); prev_[particles_] = x_; self.pin_previous.assign(prev_)
        if changed:
            previous = self.pin_previous.numpy()
            previous[body >= 0] = q[body >= 0]
            self.pin_body.assign(body); self.pin_local.assign(local); self.pin_previous.assign(previous)
            self.model.particle_flags.assign(flags)
            if self.cloths.lra > 0:
                self._lra_update()
            self.graphs.clear()

    def _lra_update(self):
        """ClothSet.lra: each held garment's particles attached to their geodesically nearest pinned particle."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        if self._lra_graph is None:
            st = getattr(self.soft, 'stretch', None) or _stretch_edges_of(self.model, self.cloths)
            e, rest = st['edges'].numpy(), st['rest'].numpy().astype(float)
            q0 = self.model.particle_q.numpy().astype(float)  # the settled hang: its longer edges keep their length
            rest = np.maximum(rest, np.linalg.norm(q0[e[:, 1]]-q0[e[:, 0]], axis=1))
            n = self.model.particle_count
            self._lra_graph = coo_matrix((np.r_[rest, rest], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                                         shape=(n, n)).tocsr()
        anchor = np.full(self.model.particle_count, -1, np.int32)
        geo = np.zeros(self.model.particle_count, np.float32)
        for k, (side, particles) in self.grip.items():
            start, stop = (r-self.cloths.start for r in self.cloths.ranges[k])
            dist, _, src = dijkstra(self._lra_graph, directed=False, indices=np.asarray(particles, int),
                                    return_predecessors=True, min_only=True)
            idx = np.arange(start, stop)
            ok = np.isfinite(dist[idx]) & (src[idx] >= 0)
            ok &= ~np.isin(idx, particles)
            ok &= dist[idx] >= float(getattr(self.cloths, 'lra_skip_m', 0.))
            anchor[idx[ok]] = src[idx[ok]]
            geo[idx[ok]] = dist[idx[ok]]
        self.lra_anchor.assign(anchor); self.lra_geo.assign(geo)
        print(f'Cloth lra: {int((anchor >= 0).sum())} particles attached to '
              f'{sum(len(p) for _, p in self.grip.values())} pinned', flush=True)

    def _update(self, state, time_s):
        bodies = state.body_q.numpy()[self.hand_bodies, :3]
        q = state.particle_q.numpy()
        joint_q = state.joint_q.numpy()
        enclosed = (self._enclosed(time_s, joint_q) if any(s != FROZEN for s in self.states)
                    else {})
        self.held = [held+1 if k in enclosed else 0 for k, held in enumerate(self.held)]
        if self.cloths.grip_pin:
            self._grip_update(state, time_s, enclosed, joint_q)
        if getattr(self.hook, 'mu_g', None) is not None:  # ClothSet.hook_grip_mu
            mu_ = np.array([float(self.cloths.hook_grip_mu) if k in self.grip else HOOK_FRICTION
                            for k in range(len(self.cloths.pins))], np.float32)
            if not np.array_equal(mu_, getattr(self, '_hook_mu_now', None)):
                self.hook.mu_g.assign(mu_)
                if getattr(self, '_hook_mu_now', None) is not None:
                    print(f'Cloth hook_grip_mu: rail friction {mu_.round(3).tolist()} at {float(time_s):.2f} s', flush=True)
                self._hook_mu_now = mu_
        body_q = state.body_q.numpy()
        for k, (start, stop) in enumerate(self.cloths.ranges):
            cloth = q[start-self.cloths.start:stop-self.cloths.start]
            if self.states[k] == FROZEN and self._prop_motion_wake(k, state, body_q, start, stop):
                self.set_state(k, HANGING, time_s)
            elif self.states[k] == FROZEN and len(bodies) and np.min(
                    np.linalg.norm(cloth[:, None]-bodies[None], axis=2)) <= self.cloths.wake_distance_m:
                self.set_state(k, HANGING, time_s)
            elif self.states[k] == HANGING and self.hook.off_hook(k, q, body_q):
                self.set_state(k, FREE, time_s)

    def _prop_motion_wake(self, k, state, body_q, start, stop):
        """A frozen garment wakes once the stand or the hamper has moved by PROP_WAKE_M or PROP_WAKE_DEG since it
        froze (a pushed hamper passed through the frozen green garment); it first moves rigidly with the
        stand by the stand's motion since then, as it would have hanging on it."""
        poses = {name: body_q[body].astype(float) for name, body in self.props.items()}
        if self.frozen_props[k] is None:
            self.frozen_props[k] = poses
            return False
        moved = False
        for name, now in poses.items():
            then = self.frozen_props[k][name]
            angle = (Rotation.from_quat(now[3:7])*Rotation.from_quat(then[3:7]).inv()).magnitude()
            moved |= np.linalg.norm(now[:3]-then[:3]) > PROP_WAKE_M or np.degrees(angle) > PROP_WAKE_DEG
        if not moved:
            return False
        if STAND in poses:
            now, then = poses[STAND], self.frozen_props[k][STAND]
            lo, hi = start-self.cloths.start, stop-self.cloths.start
            q = state.particle_q.numpy()
            delta = Rotation.from_quat(now[3:7])*Rotation.from_quat(then[3:7]).inv()
            q[lo:hi] = delta.apply(q[lo:hi]-then[:3])+now[:3]
            state.particle_q.assign(q)
        print(f'Cloth {self.cloths.garments[k].name}: a prop moved while it was frozen; woken', flush=True)
        return True

    def step(self, state_in, state_out, control, contacts, dt):
        self.last_dt = dt
        device = wp.get_device(self.model.device)
        contacts = contacts if self.forward_contacts else None
        if device.is_capturing:
            self.awake_step(state_in, state_out, control, contacts, dt)
            return
        self.steps += 1
        if self.steps % self.cloths.check_every == 0:
            self._update(state_in, self.steps*dt)
        awake = int(any(s != FROZEN for s in self.states))
        key = (awake, state_in.body_q.ptr, state_out.body_q.ptr, control.joint_f.ptr if control.joint_f is not None else 0,
               dt, id(contacts))
        graph = self.graphs.get(key)
        if graph is None:
            with wp.ScopedCapture(device=device) as capture:
                if awake:
                    self.awake_step(state_in, state_out, control, contacts, dt)
                else:
                    self.rigid.step(state_in, state_out, control, contacts, dt)
                    wp.copy(state_out.particle_q, state_in.particle_q)
                    wp.copy(state_out.particle_qd, state_in.particle_qd)
            graph = self.graphs[key] = capture.graph
        wp.capture_launch(graph)

    def awake_step(self, state_in, state_out, control, contacts, dt):
        """Rigid step, then cloth contacts (cloth and bodies at the step start; VBD evaluates them at the bodies' new
        poses), (shape_first) the contact-aware ShapeKeeper, the cloth step and HookSupport. With hand feedback the cloth step's contact
        wrenches on the hand are harvested before HookSupport moves particles (finger_feedback applies them at the next
        step)."""
        self.rigid.step(state_in, state_out, control, contacts, dt)
        shape_first = self.cloths.shape_first
        self.pipeline.collide(state_in, self.cloth_contacts)
        if shape_first:
            self.shape.apply(self.model, state_in, dt, self.cloth_contacts)
        n = self.cloths.substeps
        if n <= 1:
            self.soft.step(state_in, state_out, control, self.cloth_contacts, dt)
            if self.cloths.lra > 0:
                wp.launch(_lra_project, dim=self.model.particle_count, device=self.model.device,
                          inputs=[self.lra_anchor, self.lra_geo, float(self.cloths.lra), self.model.particle_flags,
                                  state_out.particle_q, state_out.particle_qd])
            if self.feedback is not None:
                self.feedback.harvest(state_in, state_out, self.cloth_contacts, dt)
            self._depenetrate(state_out, dt, state_in)
            if not shape_first:
                self.shape.apply(self.model, state_out, dt)
            self.hook.apply(state_out)
        else:
            # n cloth substeps against the bodies' new poses, alternating with a spare state so the last lands in state_out
            wp.copy(self._sub.body_q, state_out.body_q)
            wp.copy(self._sub.body_qd, state_out.body_qd)
            src, h = state_in, dt/n
            for k in range(n):
                dst = state_out if (n-1-k) % 2 == 0 else self._sub
                self.soft.step(src, dst, control, self.cloth_contacts, h)
                if self.cloths.lra > 0:
                    wp.launch(_lra_project, dim=self.model.particle_count, device=self.model.device,
                              inputs=[self.lra_anchor, self.lra_geo, float(self.cloths.lra), self.model.particle_flags,
                                      dst.particle_q, dst.particle_qd])
                if self.feedback is not None and k == n-1:
                    self.feedback.harvest(src, dst, self.cloth_contacts, h)
                self._depenetrate(dst, h, src)
                if not shape_first:
                    self.shape.apply(self.model, dst, h)
                self.hook.apply(dst)
                src = dst
        if self.cloths.grip_pin:  # once per physics step: the palm pose and pin velocity are per step, not per substep
            wp.launch(_grip_pin, dim=self.model.particle_count, device=self.model.device,
                      inputs=[self.pin_body, self.pin_local, self.pin_previous, state_out.body_q, dt,
                              state_out.particle_q, state_out.particle_qd])

    def awake(self):
        return int(any(s != FROZEN for s in self.states))

    def finger_feedback(self, state, control, torques, dt):
        """With hand feedback: HandFeedback.finger_torques into control.joint_f (hand dofs only), before the step that
        applies the harvested wrenches. `torques`: motor torque per actuated hand joint name."""
        if self.feedback is None:
            return
        dofs, values = self.feedback.finger_torques(state, torques, dt)
        if not values.any() and not self._feedback_written:
            return
        f = control.joint_f.numpy()
        f[dofs] = values
        control.joint_f.assign(f)
        self._feedback_written = bool(values.any())

    def reset(self, state, **kwargs):
        # Isaac Lab calls reset with an empty device mask twice per step; skip it outside graph capture.
        mask = kwargs.get('world_mask')
        capturing = wp.get_device(self.model.device).is_capturing
        if mask is not None and not capturing and not mask.numpy().any():
            return
        self.rigid.reset(state, **kwargs)
        self.soft.reset(state, **kwargs)  # garments back to the settled hang (model.particle_q)
        for k, garment_state in enumerate(self.states):
            if garment_state != FROZEN and not capturing:
                self.set_state(k, FROZEN)

    def notify_model_changed(self, flags):
        self.rigid.notify_model_changed(flags)
        self.soft.notify_model_changed(flags)

    def check_soft_state(self, state):
        if not np.isfinite(state.particle_q.numpy()).all() or not np.isfinite(state.particle_qd.numpy()).all():
            raise ValueError('Nonfinite garment state; reset is required')


CLOTHES_TASK = 'b9'  # its eai scene layout holds the stand, the hamper and the side table


def clothes_layout(scene):
    """The eai scene with the clothes task's own objects (stand, hamper, side table) from task b9's scene layout.
    The shared scene has none of them: they load only with the clothes task."""
    from humanoid_newton.runtime.project_catalog import load_household_task
    from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout
    return apply_task_scene_layout(scene, load_household_task(CLOTHES_TASK))


def clothes_scene(scene):
    """clothes_layout plus the soft-volume entry whose hooks install() routes to the garments (the scene has no
    soft sofa seat of its own)."""
    scene = clothes_layout(scene)
    scene['soft_volumes'] = [{'name': 'eai_garments'}]
    return scene


def set_prop_masses(builder, definition):
    """Scene instances with `mass_kg` get that mass, their USD inertia scaled with it (the stand is
    5.2 kg; its package says 2.6)."""
    for item in definition.get('instances', []):
        if 'mass_kg' not in item:
            continue
        (body,) = [i for i, label in enumerate(builder.body_label) if f'/objects/{item["name"]}/' in label+'/']
        scale = float(item['mass_kg'])/builder.body_mass[body]
        builder.body_mass[body] *= scale
        builder.body_inertia[body] = builder.body_inertia[body]*scale
        builder.body_inv_mass[body] /= scale
        builder.body_inv_inertia[body] = builder.body_inv_inertia[body]/scale
        print(f'Mass of {item["name"]}: {builder.body_mass[body]:.2f} kg (x{scale:.2f})', flush=True)


def install(*, friction=1., settled=SETTLED, particle_radius_m=None, self_contact_gap_m=None,
            settle_with_run_contact=False, **solver):
    """Route the scene's soft-volume hooks to the garments; the scene needs clothes_scene()'s entry. Returns a holder
    whose `cloths` is set once the scene is built. `settle_with_run_contact`: the start hang settles with the run's
    contact radius and gap; False (default): with the package's, the run's set afterwards. On, GreenLinen's start
    hang moves 2.5 cm (median, up to 6.5 cm) from the approved one."""
    from humanoid_newton.engine.home_soft import soft_volume
    holder = {}

    def load(definition, repo_root=None):
        holder['definition'] = definition
        # garment-shape contact radius (cloth thickness/2) and skin-skin distance (one sheet's thickness), package 2 mm
        # each; set before the start hang's settle (set after it, the run's 4 mm gap pushed the garments' touching tops
        # apart when they woke)
        override = {key: float(value) for key, value in (('particle_radius_m', particle_radius_m),
                                                         ('self_contact_gap_m', self_contact_gap_m)) if value is not None}
        if settle_with_run_contact:
            holder['cloths'] = load_cloths(definition, settled=settled, friction=friction, cfg_override=override, **solver)
        else:
            holder['cloths'] = load_cloths(definition, settled=settled, friction=friction, **solver)
            holder['cloths'].cfg.update(override)
        if getattr(holder['cloths'], 'cfg_set', None):  # ClothSet.cfg_set
            holder['cloths'].cfg.update({k: float(v) for k, v in holder['cloths'].cfg_set.items()})
            print(f'Cloth cfg_set: {holder["cloths"].cfg_set}', flush=True)
        return [holder['cloths']]

    def add(builder, volumes):
        add_cloths(builder, volumes[0])
        set_prop_masses(builder, holder['definition'])

    soft_volume.load_soft_volumes, soft_volume.add_soft_volumes, soft_volume.SoftVolumeSolver = load, add, ClothSolver
    return holder
