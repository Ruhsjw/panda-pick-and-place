#!/usr/bin/env python3
"""Pick-and-place for the MEAM 5200 final.

match stacks the static blocks and stops. It does not go to the
turntable. match with a number still limits how many static blocks
are taken.

Block height comes from the pad: 0.225 m on the pad, 0.275 m on the
rectangular block. The camera z is only used to tell those two apart.
The goal pad center is GOAL_XY.

    python3 labs/final/final.py pick
    python3 labs/final/final.py stack
    python3 labs/final/final.py match
    python3 labs/final/final.py match 2

The arm moves to the start pose, then waits for Enter. A rectangular
block is picked across its short side.
"""

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lib.calcAngDiff import calcAngDiff
from lib.calcJacobian import calcJacobian
from lib.calculateFK import FK
from lib.IK_position_null import IK
from lib.IK_velocity_null import IK_velocity_null


# Robot bases in the current launch file: red at world y=-0.99, blue at +0.99.
# Pad centers below are already in that robot's base frame, which is the frame
# used by FK and IK. They match the raised 0.25 m pads in final.world and the
# static-block spawn positions (world y = ±1.159).
#
# Pads are 0.25 m squares. The drawing center, x=0.562, is off the inner
# edge. x=0.662 is on the pad but still toward that edge. The middle of
# the top is 5 cm further out. Static and goal share this x.
# y is 3 cm toward the turntable from the drawing. The pad is 25 cm
# across, so this is still about 9 cm inside the edge.
STATIC_XY = {
    "red": np.array([0.712, -0.139]),
    "blue": np.array([0.712, 0.139]),
}
# Goal pad, already in the BASE frame. It is the other raised pad on your table,
# the colored one you score on. Camera readings are not used to find it.
#
# Conversion, because FK/IK live in the base frame and the arena drawing is in
# the world frame. The axes are parallel, so only y changes:
#     x_base = x_world
#     y_base = y_world - y_base_in_world
#     z_base = z_world
# Red's base is at world y = -0.99. That pad is at world (0.562, -0.821, 0.20):
#     y_base = -0.821 - (-0.99) = 0.169
# Blue's base is at world y = +0.99. Its pad is at world (0.562, 0.821, 0.20):
#     y_base = 0.821 - 0.99 = -0.169
# Same x as the static pad. y is 3 cm toward the turntable.
GOAL_XY = {
    "red": np.array([0.712, 0.199]),
    "blue": np.array([0.712, -0.199]),
}

# Turntable center is the world origin. In the base frame that is (0, ±0.99).
# Only the near rim is inside the arm's reach for a top-down grasp (~0.80 m).
TURNTABLE_XY = {
    "red": np.array([0.0, 0.99]),
    "blue": np.array([0.0, -0.99]),
}
WATCH_XY = {
    "red": np.array([0.0, 0.55]),
    "blue": np.array([0.0, -0.55]),
}
WATCH_Z = 0.48
# Top-down inverse kinematics still solves on a sphere of about this radius
# around the base. Used to cap the hover height near the turntable.
MAX_REACH = 0.83
# A dynamic block farther than this from the base is left alone.
DYN_REACH = 0.775
# The hand is aimed where the block will be this many seconds from now:
# while following, to cancel the lag of the follow loop, and at the grasp,
# because the fingers need time to close.
HOVER_LEAD = 0.5
CLOSE_LEAD = 0.6

PLATFORM_Z = 0.20          # top of a raised pad and of the turntable, meters
MIN_COMMAND_Z = 0.23       # lowest end-effector height this script will command
HOVER_CLEARANCE = 0.12     # meters above a turntable block while following it
# Stop this far above the block center. A 50 mm block's top is 25 mm above
# its center, so 10 mm puts the finger pads on the upper half of the block and
# leaves the palm 30 mm clear of its top face.
GRASP_ABOVE = 0.015
# Both grippers stopped near 36 mm, short of a 50 mm face, so the hand was
# low on the block. Blue was the lower of the two, so it is raised further.
GRASP_LIFT = {"red": 0.0, "blue": 0.005}
# Every block is 50 mm tall. A block whose bottom is `level` blocks above a
# pad has its center 25 mm + level * 50 mm above that pad. On the goal pad
# level counts the tower; on the static pad level 1 is the cube that sits on
# the rectangular block.
BLOCK_SIZE = 0.05
# The camera height of a block on the real arm was 13 mm too high for one
# block and 24 mm too low for another in the same picture. A grasp planned
# from it pressed the block into the goal pad. So the camera height is only
# used to tell a cube on the pad from the cube on the rectangular block.
STATIC_TOP_LEVEL = 1       # highest level a cube can have on the static pad
LEVEL_SPLIT = 0.025        # a cube this much above the lowest cube is on a block
# Let go this far above where the block will rest. A grasp that is off to
# the side holds the block lower in the fingers than a centered one, and
# the planned height then drives that low corner into the goal pad. 15 mm
# covers that. Pressing the block down stops the real arm with a collision
# reflex; a short drop does not knock a 50 mm cube off the pad.
STACK_GAP = 0.015
STACK_APPROACH = 0.07      # come in this far above the grasp height, then straight down
STACK_CLEAR = 0.04         # the held block arrives this far above its release height
STACK_RISE = 0.10          # straight up from the tower before moving sideways
STACK_SETTLE = 0.0         # the arm command already waits for the motion to finish
MAX_STACK = 4              # three cubes and one rectangular block on the static pad
# The second look at a static block, with the camera straight above it.
LOOK_DISTANCE = 0.21       # from the camera to the block's top face, meters
LOOK_DISTANCE_MIN = 0.16   # where the arm cannot reach that high, no closer than this
LOOK_SETTLE = 0.2          # seconds for the camera picture to catch up with the arm
LOOK_SECONDS = 0.4         # seconds of camera readings per look
LOOK_AGAIN = 0.025         # look once more if the block is this far from the camera's aim
CAMERA_FIX_LIMIT = 0.18    # largest hand-frame camera shift this script will keep, meters
CAMERA_SCALE_OK = (0.80, 1.25)     # read/true distance inside this: nothing is changed
CAMERA_SCALE_RANGE = (0.25, 4.0)   # outside this the reading is not a block on a pad
CAMERA_SLOPE_LIMIT = 0.8   # sideways error per meter of distance; more is not believed
CAMERA_AGREE = 0.025       # blocks must agree on the sideways error to this, meters
CAMERA_FIX_HOURS = 6.0     # a saved camera offset older than this is not used
# safe_move_to_position takes as long as its slowest joint needs, and never
# less than about 3.3 s. So a stack is fast when it uses few moves and none of
# them turns one joint far. These are the joint speed limits it divides by.
JOINT_SPEED = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
WRIST_LIMIT = 2.85         # rad; the last joint stops at 2.897
# Highest the hand goes over the goal pad with the fingers pointing down.
# That leaves room for a tower of seven blocks.
TOWER_REACH_Z = 0.62
# A block taken off the turntable is carried to the tower in one move. It has
# to be this far up before it has gone 4 cm sideways, because the other
# blocks keep riding past.
TURNTABLE_LIFT = 0.06
# Dynamic stacking has no clock. Static stacking is kept inside three minutes
# by not making a second camera trip for every block.
LOWER_SECONDS = 4.3        # from reading the fingers over the tower to letting go
SCAN_Z = 0.50              # high enough to see the pad, low enough to reach x=0.71
PAD_RADIUS = 0.18          # a detection must land inside this radius of the pad
READY = np.array([0.0, 0.0, 0.0, -np.pi / 2, 0.0, np.pi / 2, np.pi / 4])
# Extra guesses for poses out over the turntable, where the neutral seed fails.
STRETCH_SEEDS = (
    np.array([0.2, 0.6, 0.3, -1.6, 0.2, 2.2, 0.8]),
    np.array([-0.2, 0.6, -0.3, -1.6, -0.2, 2.2, -0.2]),
    np.array([0.0, 0.8, 0.0, -1.8, 0.0, 2.4, 0.4]),
)

# Added to the grasp yaw if the fingers are turned 90 degrees from the block.
YAW_BIAS = 0.0
TRACK_KP = 2.0
TRACK_KR = 1.5
MAX_JOINT_SPEED = 0.9     # rad/s; a reversal then stays under the 2 rad/s safety gate
MAX_LINEAR_SPEED = 0.20   # m/s of the gripper while following
CHASE_SPEED = 0.25        # m/s of the gripper while it comes down on a moving block
ALIGN_XY = 0.025          # meters; start the descent only inside this
ALIGN_HOLD = 0.35         # seconds of being aligned before descending


def level_gripper(R_block, yaw_bias=0.0):
    """Gripper orientation that points the fingers straight down.

    The block rotation is only used to choose the yaw, and only its horizontal
    part. A noisy tag tilt cannot tip the wrist into the table.
    """
    R_block = np.asarray(R_block, dtype=float).reshape(3, 3)
    # The first block axis that lies flat. An axis that points up or down has
    # only noise left in its horizontal part and would give a random yaw.
    x = np.array([1.0, 0.0, 0.0])
    for i in range(3):
        axis = R_block[:, i].copy()
        axis[2] = 0.0
        length = np.linalg.norm(axis)
        if length > 0.5:
            x = axis / length
            break

    c, s = np.cos(yaw_bias), np.sin(yaw_bias)
    x = np.array([c * x[0] - s * x[1], s * x[0] + c * x[1], 0.0])
    x = x / np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def rotate_yaw_90(R):
    """Same downward fingers, opened along the other horizontal axis."""
    x, y, z = R[:, 0], R[:, 1], R[:, 2]
    return np.column_stack([y, -x, z])


def pose_matrix(R, position):
    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = np.asarray(position, dtype=float).reshape(3)
    return H


def command_z(block_z, clearance):
    """Height to send the end effector to. Never below MIN_COMMAND_Z."""
    return max(float(block_z) + clearance, MIN_COMMAND_Z)


def grasp_height(block_z):
    """End-effector height for a grasp: above the detected center."""
    return command_z(block_z, GRASP_ABOVE)


def clamp_height(xy, z):
    """Lower z until the point is inside MAX_REACH. None if it cannot be."""
    flat = float(np.linalg.norm(np.asarray(xy, dtype=float).reshape(2)))
    if flat >= MAX_REACH:
        return None
    z_cap = float(np.sqrt(MAX_REACH ** 2 - flat ** 2))
    z = min(float(z), z_cap)
    if z < MIN_COMMAND_Z:
        return None
    return z


def quick_ik(fk, q, target, iterations=8, strict=False):
    """A few damped Newton steps from q to a pose a few centimeters away.

    IK.inverse also pulls every joint toward the middle of its range and
    takes a quarter of a second or more. While following a moving block the
    loop has to run several times faster than that. Returns (q, True) when
    the pose is met to half a millimeter, else (q, False).
    """
    q = np.asarray(q, dtype=float).reshape(7).copy()
    target = np.asarray(target, dtype=float).reshape(4, 4)
    for _ in range(iterations):
        _, T = fk.forward(q)
        displacement, axis = IK.displacement_and_axis(target, T)
        if (float(np.linalg.norm(displacement)) < (8e-5 if strict else 5e-4)
                and float(np.linalg.norm(axis)) < (8e-4 if strict else 2e-3)):
            return q, True
        J = calcJacobian(q)
        twist = np.concatenate([displacement, axis])
        # Damped, so that a target at the edge of reach does not throw the elbow.
        dq = J.T @ np.linalg.solve(J @ J.T + 4e-4 * np.eye(6), twist)
        q = np.clip(q + dq, IK.lower + 1e-3, IK.upper - 1e-3)
    _, T = fk.forward(q)
    displacement, axis = IK.displacement_and_axis(target, T)
    ok = float(np.linalg.norm(displacement)) < 1.5e-3 and float(np.linalg.norm(axis)) < 5e-3
    return q, ok


def vertical_limit(xy):
    """Upper bound on hand z for a vertical tool, independent of yaw.

    The shoulder is at 0.333 m. Even with both links fully extended
    and the 88 mm flange offset pointing radially out, the wrist has
    to be 210 mm above the hand. This only rejects impossible targets.
    """
    reach = np.hypot(0.316, 0.0825) + np.hypot(0.384, 0.0825)
    radius = max(0.0, float(np.linalg.norm(xy)) - 0.088)
    if radius > reach:
        return -np.inf
    return 0.333 - 0.210 + np.sqrt(reach ** 2 - radius ** 2)


class StaticIK(IK):
    """Quick first attempt for each static pose, with full pose validation."""

    def inverse(self, target, seed, alpha, method="J_pseudo"):
        if target[2, 2] < -0.999999 and target[2, 3] > vertical_limit(target[:2, 3]) + 0.001:
            return seed, [], False, "Outside vertical reach"
        q, ok = quick_ik(self.fk, seed, target, iterations=14, strict=True)
        # Check the actual rotation angle too. The skew error alone vanishes
        # at 180 degrees, and quick_ik normally allows a looser tolerance.
        if ok and self.is_valid_solution(q, target)[0]:
            return q, [q], True, "Solution found"
        return super().inverse(target, seed, alpha=alpha)


def solve_pose(ik, position, R, seeds):
    """Return the first joint solution that puts the end effector on target.

    Earlier seeds win, so the arm's current configuration is tried before the
    stretched turntable guesses. Returns (q, True) or (None, False).
    """
    target = pose_matrix(R, position)
    tried = []
    for seed in list(seeds) + list(STRETCH_SEEDS):
        seed = np.asarray(seed, dtype=float).reshape(7)
        key = tuple(np.round(seed, 5))
        if key in tried:
            continue
        tried.append(key)
        q, _, ok, _ = ik.inverse(target, seed, alpha=0.4)
        if ok:
            return q, True
    return None, False


# What the camera has been found to be off by. to_base applies it to every
# reading. "source" says where the numbers came from, for the log.
#   fix    a shift in the hand's own x and y, meters: a camera that sits
#          beside where the course constants put it.
#   scale  read distance / true distance along the camera's line of sight.
#   slope  a shift in the hand's x and y per meter of true distance.
# scale and slope stay 1 and 0 unless the first scan shows that distances
# are wrong (measure_camera).
CAMERA = {"fix": np.zeros(2), "scale": 1.0, "slope": np.zeros(2), "source": "not measured"}


def camera_shift(distance):
    """The correction, in the hand's x and y, for a tag `distance` meters
    from the lens."""
    return CAMERA["fix"] + CAMERA["slope"] * float(distance)


def on_hardware():
    """True on the real arm. The simulator sets /use_sim_time."""
    import rospy

    return not rospy.get_param("/use_sim_time", False)


def camera_fix_file(team):
    """Where the measured camera offset is kept between runs.

    A dynamic-only run has no static block to measure it on, so it starts
    from the last value measured on this computer for this team. The file
    name carries the computer's name, so a folder copied to another arm's
    computer does not bring that arm the wrong numbers. The real arm and the
    simulator keep separate files.
    """
    import socket

    kind = "robot" if on_hardware() else "sim"
    name = "camera_offset_{0}_{1}_{2}.txt".format(team, kind, socket.gethostname())
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


def load_camera_fix(team):
    """Start from the camera offset a run on this computer measured within
    the last CAMERA_FIX_HOURS. Older numbers are from another lab session."""
    import time

    path = camera_fix_file(team)
    try:
        if time.time() - os.path.getmtime(path) > CAMERA_FIX_HOURS * 3600.0:
            return
        with open(path) as handle:
            values = [float(v) for v in handle.readline().split()]
        if len(values) == 2:
            values += [1.0, 0.0, 0.0]
        if len(values) != 5 or not np.isfinite(values).all():
            raise ValueError("unusable numbers")
        if float(np.hypot(values[0], values[1])) > CAMERA_FIX_LIMIT:
            raise ValueError("unusable numbers")
        if not CAMERA_SCALE_RANGE[0] <= values[2] <= CAMERA_SCALE_RANGE[1]:
            raise ValueError("unusable numbers")
        if float(np.hypot(values[3], values[4])) > CAMERA_SLOPE_LIMIT:
            raise ValueError("unusable numbers")
    except (OSError, ValueError):
        return
    CAMERA["fix"] = np.array(values[:2])
    CAMERA["scale"] = float(values[2])
    CAMERA["slope"] = np.array(values[3:])
    CAMERA["source"] = "from an earlier run"
    print("Camera offset from an earlier run: {x:+.1f} mm, {y:+.1f} mm in the hand frame.".format(
        x=values[0] * 1000.0, y=values[1] * 1000.0
    ))
    if CAMERA["scale"] != 1.0:
        print("Camera distances from that run: read at {s:.3f} of true, sideways {x:+.3f}, {y:+.3f} per meter.".format(
            s=CAMERA["scale"], x=CAMERA["slope"][0], y=CAMERA["slope"][1]
        ))
    print("It is in", path)
    print("Delete that file if the camera was moved. pick, stack and match measure it again anyway.")


def save_camera_fix(team):
    try:
        with open(camera_fix_file(team), "w") as handle:
            handle.write("{0:.5f} {1:.5f} {2:.5f} {3:.5f} {4:.5f}\n".format(
                CAMERA["fix"][0], CAMERA["fix"][1], CAMERA["scale"], CAMERA["slope"][0], CAMERA["slope"][1]
            ))
    except OSError as error:
        print("Could not save the camera offset:", error)


def to_base(T0e, H_ee_cam, H_cam):
    """One camera detection as a block pose in the base frame.

    Distance corrections use vertical views. The optional angled view
    uses the full camera transform without any distance correction.
    """
    H_cam = np.array(H_cam, dtype=float).reshape(4, 4)
    tag = H_cam[2, 3] - BLOCK_SIZE / 2.0
    if CAMERA["scale"] != 1.0:
        tag = tag / CAMERA["scale"]
        H_cam[2, 3] = tag + BLOCK_SIZE / 2.0
    H = T0e @ H_ee_cam @ H_cam
    shift = camera_shift(tag)
    H[:2, 3] += T0e[:2, 0] * shift[0] + T0e[:2, 1] * shift[1]
    return H


def long_axis_yaw(R):
    """Yaw of a rectangular block's long side, in (-90, 90] degrees.

    The fingers close on a 50.8 mm side. The long side is 101.6 mm and does
    not fit in the gripper, so this yaw is the one the fingers must NOT
    close along. The course simulator stores that side as the model's x
    axis. The course camera code stores it as the block frame's z axis
    (getBlockPose.py: "Long axis is the block-frame z axis"). The same
    block turned halfway around has the same long side.
    """
    R = np.asarray(R, dtype=float).reshape(3, 3)
    try:
        hardware = on_hardware()
    except Exception:
        hardware = False
    order = (2, 0, 1) if hardware else (0, 1, 2)
    flat = None
    for index in order:
        candidate = R[:2, index]
        if float(np.linalg.norm(candidate)) >= 0.5:
            flat = candidate
            break
    if flat is None:
        flat = R[:2, 0]
    yaw = float(np.arctan2(flat[1], flat[0]))
    return (yaw + np.pi / 2.0) % np.pi - np.pi / 2.0


def block_yaw(R):
    """How far a cube's side faces are turned about the vertical, in radians
    within (-45, 45] degrees.

    A cube looks the same every quarter turn, so that range holds every way
    it can lie. The yaw comes from the block axis that lies flattest; the tag
    tilt is the noisy part of a detection and does not enter.
    """
    R = np.asarray(R, dtype=float).reshape(3, 3)
    flat = [float(np.hypot(R[0, i], R[1, i])) for i in range(3)]
    i = int(np.argmax(flat))
    yaw = float(np.arctan2(R[1, i], R[0, i]))
    return (yaw + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0


def block_tilt(R):
    """Angle between the block's most upright axis and the vertical, radians.
    A block lying flat has zero; the rest is detection noise."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    return float(np.arccos(min(1.0, float(np.max(np.abs(R[2, :]))))))


class Seen:
    """One block as the camera saw it over a short window, in the base frame.

    p is the median position, which one wild frame cannot move. yaw is the
    mean of the cube yaws, taken on the circle of quarter turns so that
    readings of 44 and -44 degrees average to 45 and not to 0. R is that yaw
    as a rotation with the block's z axis up. n is the number of frames.

    hand_axes is the hand's x and y axes on the floor while it looked,
    camera_z the height of the lens, distance how far below the lens the
    block's upper face was, and shift the camera correction that was in use.
    With them a reading taken before the camera was measured can be corrected
    afterwards (see xy).
    """

    def __init__(self, name, samples, hand_axes=None, camera_z=None):
        self.name = name
        self.n = len(samples)
        self.hand_axes = None if hand_axes is None else np.array(hand_axes, dtype=float).reshape(2, 2)
        positions = np.array([H[:3, 3] for H in samples], dtype=float)
        self.p = np.median(positions, axis=0)
        self.camera_z = None if camera_z is None else float(camera_z)
        self.scale = float(CAMERA["scale"])
        self.distance = None if camera_z is None else self.camera_z - float(self.p[2]) - BLOCK_SIZE / 2.0
        self.shift = np.zeros(2) if self.distance is None else camera_shift(self.distance)
        self.spread = float(np.max(np.linalg.norm(positions[:, :2] - self.p[:2], axis=1)))
        self.rect = "rect" in name.lower()
        if self.rect:
            yaws = np.array([long_axis_yaw(H[:3, :3]) for H in samples])
            # Half a turn, not a quarter turn: the long side is not a square face.
            self.yaw = float(np.arctan2(np.mean(np.sin(2.0 * yaws)), np.mean(np.cos(2.0 * yaws))) / 2.0)
        else:
            yaws = np.array([block_yaw(H[:3, :3]) for H in samples])
            self.yaw = float(np.arctan2(np.mean(np.sin(4.0 * yaws)), np.mean(np.cos(4.0 * yaws))) / 4.0)
        self.tilt = float(np.median([block_tilt(H[:3, :3]) for H in samples]))
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        self.R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self.level = 0

    def xy(self):
        """Where the block is on the floor, by the camera correction known now."""
        if self.hand_axes is None or self.distance is None:
            return self.p[:2].copy()
        return self.p[:2] + self.hand_axes @ (camera_shift(self.distance) - self.shift)

    def distance_ratio(self):
        """Distance the detector reported to this block's upper face, over
        the distance to the upper face of a block lying on a pad. 1 when the
        camera is right and the block is on a pad, 0.87 for the cube on the
        rectangular block seen from the scan pose. None with no camera height."""
        if self.distance is None:
            return None
        true = self.camera_z - (PLATFORM_Z + BLOCK_SIZE)
        if true < 0.05:
            return None
        return self.distance * self.scale / true

    def is_cube(self):
        return not self.rect


def center_height(level):
    """Height of the center of a block whose bottom is `level` blocks above a pad."""
    return PLATFORM_Z + BLOCK_SIZE / 2.0 + BLOCK_SIZE * int(level)


def static_candidates(seen, team, raised=(), wide=False):
    """Blocks on the static pad, the cube on the rectangular block first.

    A block belongs to the static pad by where it is, not by its name: the
    cubes put there in the lab do not always carry a static tag. A rectangular
    block lies flat on the pad. It is taken across its short side, after the
    cube that was sitting on it.

    Each cube gets a level, 0 on the pad or 1 on the rectangular block. A
    cube within 7 cm of the rectangle is on it. With two or more cubes the
    others are compared with the lowest one: 2.5 cm on a good camera, 2 cm
    when every reading is up near 0.45 m, because that camera squashes a
    real 5 cm gap down to about 2 cm. One cube and no rectangle nearby
    cannot be told apart at 0.45 m, so it is taken as the stack and lowered
    one block if the fingers close on nothing. `raised` names cubes the
    hand has already touched while going to level 0.

    wide is set when the camera's sideways error is not measured yet, so a
    block can be reported 15 cm off. Blocks nearer the static pad than the
    turntable are kept, out to 40 cm, and grasped only after a close look
    puts them on the pad.
    """
    center = STATIC_XY[team]

    def near(block):
        dist = float(np.linalg.norm(block.xy() - center))
        if not wide:
            return dist <= PAD_RADIUS
        table = float(np.linalg.norm(block.xy() - TURNTABLE_XY[team]))
        return dist <= 0.40 and dist + 0.05 < table

    on_pad = [s for s in seen.values() if near(s)]
    cubes = [s for s in on_pad if s.is_cube()]
    rects = [s for s in on_pad if not s.is_cube()]
    for s in rects:
        s.level = 0
    if not cubes and not rects:
        return []
    if cubes:
        heights = np.array([float(s.p[2]) for s in cubes])
        middle = float(np.median(heights))
        standing = heights[heights >= middle - 0.08]
        floor = float(np.min(standing)) if standing.size else middle
        # A real 5 cm step is about 2 cm when every distance reads short.
        split = 0.020 if floor >= 0.40 else LEVEL_SPLIT
        for s in cubes:
            on_rect = any(float(np.linalg.norm(s.xy() - r.xy())) < 0.07 for r in rects)
            if len(cubes) >= 2:
                high = on_rect or float(s.p[2]) - floor > split
            else:
                z = float(s.p[2])
                high = on_rect or (0.24 < z < 0.36) or z >= 0.40
            s.level = STATIC_TOP_LEVEL if (high or s.name in raised) else 0
    blocks = cubes + rects
    # The cube on the rectangle first, then the rectangle, then the other cubes.
    # Two blocks then still include the rectangle, and the turntable fits in
    # the three minutes.
    blocks.sort(key=lambda s: (-s.level, 0 if s.rect else 1, -float(s.p[2])))
    return blocks


def link_z_min(fk, q):
    """Lowest z among the wrist and gripper. Joints 1-2 stay in the base."""
    joints, _ = fk.forward(q)
    return float(np.min(joints[3:, 2]))


def path_is_clear(fk, q_start, q_goal, floor=0.20):
    for alpha in np.linspace(0.0, 1.0, 11):
        if link_z_min(fk, (1.0 - alpha) * q_start + alpha * q_goal) < floor:
            return False
    return True


def run_check():
    """Solve the poses this script will command, with no ROS and no robot."""
    fk = FK()
    ik = IK(max_steps=400)
    R = np.diag([1.0, -1.0, -1.0])
    ok_all = True
    for team in ("red", "blue"):
        static_xy = STATIC_XY[team]
        goal_xy = GOAL_XY[team]
        dyn_xy = np.array([WATCH_XY[team][0], TURNTABLE_XY[team][1] - np.sign(TURNTABLE_XY[team][1]) * 0.28])
        on_pad = center_height(0)
        on_block = center_height(STATIC_TOP_LEVEL)
        waypoints = [
            ("scan", np.array([static_xy[0], static_xy[1], SCAN_Z])),
            ("look", np.array([static_xy[0], static_xy[1], on_block + BLOCK_SIZE / 2.0 + LOOK_DISTANCE - 0.05])),
            ("grasp_high", np.array([static_xy[0], static_xy[1], grasp_height(on_block)])),
            ("grasp", np.array([static_xy[0], static_xy[1], grasp_height(on_pad)])),
            ("lift", np.array([static_xy[0], static_xy[1], grasp_height(on_pad) + STACK_APPROACH])),
            ("goal_hover", np.array([goal_xy[0], goal_xy[1], tower_heights(0, GRASP_ABOVE)[1]])),
            ("goal", np.array([goal_xy[0], goal_xy[1], tower_heights(0, GRASP_ABOVE)[0]])),
            ("tower_top", np.array([goal_xy[0], goal_xy[1], TOWER_REACH_Z])),
            ("watch", np.array([WATCH_XY[team][0], WATCH_XY[team][1], WATCH_Z])),
            ("dyn_hover", np.array([dyn_xy[0], dyn_xy[1], command_z(on_pad, HOVER_CLEARANCE)])),
            ("dyn_grasp", np.array([dyn_xy[0], dyn_xy[1], on_pad])),
        ]
        q = READY.copy()
        print("team", team)
        for name, position in waypoints:
            # The turntable watch starts from the ready pose, not from the goal pad.
            if name == "watch":
                q = READY.copy()
            q_next, success = solve_pose(ik, position, R, [q, READY])
            clear = success and path_is_clear(fk, q, q_next)
            _, T = fk.forward(q_next if success else q)
            err = np.linalg.norm(T[:3, 3] - position) if success else float("inf")
            print(
                "  {name:11s}  ik={ok}  path_clear={clear}  ee_err={err:.4f}".format(
                    name=name, ok=success, clear=clear, err=err
                )
            )
            ok_all = ok_all and success and clear and err < 1e-3
            if success:
                q = q_next
    if not ok_all:
        raise SystemExit("check failed")
    print("check passed")


# Set by move_to: True when the last move ended because the arm felt a
# collision. The steps that expect to come near something read it.
MOVE = {"contact": False}
# When Enter was pressed. Every move prints the seconds since then, so a log
# from the real arm shows where the time went.
CLOCK = {"t0": None}


def since_start():
    from core.utils import time_in_seconds

    return 0.0 if CLOCK["t0"] is None else time_in_seconds() - CLOCK["t0"]


def touched(arm):
    """True while the real arm reports a collision, or is stopped by one.

    has_collided() is the force reading of this instant and can be over by
    the time a move has returned. What stays is the reflex mode the arm
    stops in (robot mode 4), until it is reset. Always False in the
    simulator.
    """
    try:
        if arm.has_collided():
            return True
        return on_hardware() and int(arm.get_robot_status()["robot_mode"]) == 4
    except Exception:
        return False


def accepts(method, name):
    """True when a method of the course interface takes this argument."""
    import inspect

    try:
        return name in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def clear_reflex(arm):
    """Clear a collision reflex. Asking for the current joints does not move the arm."""
    import rospy

    if not on_hardware() or not hasattr(arm, "safe_move_to_touch"):
        return False
    print("Resetting the collision reflex.")
    q_now = np.array(arm.get_positions(), dtype=float).reshape(7)
    try:
        if accepts(arm.safe_move_to_touch, "timeout") and accepts(arm.safe_move_to_touch, "threshold"):
            # It returns once every joint is within the threshold of where it already is.
            arm.safe_move_to_touch(q_now, timeout=3.0, threshold=0.01)
        else:
            arm.safe_move_to_touch(q_now)
    except Exception as error:
        print("Could not reset the reflex:", error)
        return False
    rospy.sleep(0.3)
    if not wait_until_movable(arm):
        print("The arm did not return to Move after the reflex reset.")
        print_arm_status(arm)
        return False
    if touched(arm):
        print("The arm still reports a collision or an error.")
        return False
    print("The arm is free again at t={:.1f} s.".format(since_start()))
    return True


def wait_until_movable(arm, seconds=3.0):
    """Wait until the real arm says it can take a move. Mode 2 is Move."""
    import rospy
    from core.utils import time_in_seconds

    if not on_hardware():
        return True
    deadline = time_in_seconds() + seconds
    mode = None
    while time_in_seconds() < deadline and not rospy.is_shutdown():
        try:
            mode = arm.get_robot_status().get("robot_mode")
            value = getattr(mode, "value", mode)
            if value == 2 and not arm.has_collided():
                return True
        except Exception as error:
            print("Could not read the arm status:", error)
            return False
        rospy.sleep(0.1)
    print("The arm is in mode {0}, not Move.".format(mode))
    return False


def print_arm_status(arm):
    """Print robot mode and errors after a move fails."""
    try:
        if not on_hardware():
            return
        status = arm.get_robot_status()
        errors = [name for name, on in dict(status.get("errors") or {}).items() if on]
        print("  arm status: mode {m}, errors {e}, collision flag {c}".format(
            m=status.get("robot_mode"), e=errors or "none", c=bool(arm.has_collided())
        ))
    except Exception as error:
        print("  arm status not available:", error)


def move_to(arm, q, label, settle=0.15):
    q = np.asarray(q, dtype=float).reshape(7)
    import rospy

    # safe_move_to_position checks `test` a hundred times a second while the
    # arm moves. It is used here only to remember a collision: the force
    # reading can be over before the move has returned.
    felt = {"hit": False}

    def remember():
        if not felt["hit"] and touched(arm):
            felt["hit"] = True
        return False

    watched = accepts(arm.safe_move_to_position, "test")
    for attempt in (1, 2):
        MOVE["contact"] = False
        felt["hit"] = False
        before = np.array(arm.get_positions(), dtype=float).reshape(7)
        print(label)
        print("  target joints", np.round(q, 3))
        if watched:
            arm.safe_move_to_position(q, timeout=20.0, test=remember)
        else:
            arm.safe_move_to_position(q, timeout=20.0)
        after = np.array(arm.get_positions(), dtype=float).reshape(7)
        error = float(np.linalg.norm(after - q))
        # The trajectory server aborts if the arm is still moving when the
        # goal time expires ("Exceeded Max Goal Velocity Threshold"). Holding
        # a block makes that more likely. Settle, then try the same joints once.
        rospy.sleep(settle)
        if felt["hit"] or touched(arm):
            # A collision just short of the target can leave a small joint
            # error. Treat it as contact, not as an arrival.
            MOVE["contact"] = True
            print("CONTACT at t={t:.1f} s. {label} ended {e:.3f} rad from its target with the arm reporting a collision.".format(
                t=since_start(), label=label, e=error
            ))
            return False
        if error <= 0.08:
            moved = float(np.linalg.norm(after - before))
            print("  arrived at t={t:.1f} s, joint error {e:.3f} rad, moved {m:.3f} rad".format(
                t=since_start(), e=error, m=moved
            ))
            return True
        print("STOP. {label} did not reach the target (joint error {e:.3f} rad).".format(label=label, e=error))
        print_arm_status(arm)
        if attempt == 1:
            print("Waiting for the arm to settle, then retrying this step once.")
            rospy.sleep(0.8)
            continue
        print("The arm is at", np.round(after, 3))
        print("If the log says the pose hits the table, do not retry lower. Ask the TA.")
        return False
    return False


def read_once(arm, detector, fk):
    """One camera frame, transformed into the base frame."""
    q = np.array(arm.get_positions(), dtype=float).reshape(7)
    _, T0e = fk.forward(q)
    H_ee_cam = np.asarray(detector.get_H_ee_camera(), dtype=float).reshape(4, 4)
    found = {}
    for name, H_cam in detector.get_detections():
        found[str(name)] = to_base(T0e, H_ee_cam, H_cam)
    return found


def collect_blocks(arm, detector, fk, seconds=2.0):
    """What the camera sees over a short window with the arm still.
    Returns {name: Seen}."""
    import rospy
    from core.utils import time_in_seconds

    buckets = {}
    _, T0e = fk.forward(np.array(arm.get_positions(), dtype=float).reshape(7))
    H_ee_cam = np.asarray(detector.get_H_ee_camera(), dtype=float).reshape(4, 4)
    camera_z = float((T0e @ H_ee_cam)[2, 3])
    t_end = time_in_seconds() + seconds
    while time_in_seconds() < t_end and not rospy.is_shutdown():
        for name, H_base in read_once(arm, detector, fk).items():
            buckets.setdefault(name, []).append(H_base)
        rospy.sleep(0.1)
    return {name: Seen(name, samples, T0e[:2, :2], camera_z) for name, samples in buckets.items()}


def print_blocks(seen, team):
    center = STATIC_XY[team]
    if not seen:
        print("No blocks in the camera view.")
        print("The wrist camera has to point at the pad. Look pose aims the fingers straight down.")
        return
    print("Blocks in the base frame (meters):")
    for name, s in sorted(seen.items(), key=lambda item: item[0]):
        xy = s.xy()
        dist = float(np.linalg.norm(xy - center))
        print(
            "  {name:16s}  x={x:7.3f}  y={y:7.3f}  z={z:6.3f}  yaw={yaw:+5.1f} deg  tilt={tilt:4.1f} deg"
            "  frames={n:2d}  pad_dist={d:5.3f}".format(
                name=name, x=xy[0], y=xy[1], z=s.p[2], yaw=np.degrees(s.yaw), tilt=np.degrees(s.tilt),
                n=s.n, d=dist
            )
        )
    print("Static pad center is x={x:.3f} y={y:.3f}. Camera z is not used to set the grasp height.".format(
        x=center[0], y=center[1]
    ))


def gripper_gap(arm):
    """Distance between the two finger pads in meters, or None with no reading."""
    fingers = np.array(arm.get_gripper_state().get("position", []), dtype=float)
    if fingers.size < 2:
        return None
    return float(np.sum(np.abs(fingers[:2])))


def close_fingers(arm):
    """Close on a block and say how long the gripper took."""
    import rospy
    from core.utils import time_in_seconds

    print("Closing gripper at t={:.1f} s. Waiting for the controller.".format(since_start()), flush=True)
    t0 = time_in_seconds()
    arm.close_gripper()
    rospy.sleep(0.15)
    gap = gripper_gap(arm)
    print("Gripper closed in {t:.1f} s (t={now:.1f} s), fingers {g} apart.".format(
        t=time_in_seconds() - t0, now=since_start(),
        g="unknown" if gap is None else "{:.1f} mm".format(gap * 1000.0)
    ))
    if gap is not None and 0.016 <= gap < 0.042:
        print("That is narrower than a 50 mm cube. The block is probably held by a corner.")


def open_fingers(arm, wait=0.3):
    import rospy
    from core.utils import time_in_seconds

    t0 = time_in_seconds()
    arm.open_gripper()
    rospy.sleep(wait)
    print("Gripper opened in {t:.1f} s (t={now:.1f} s).".format(t=time_in_seconds() - t0, now=since_start()))


def track_step(fk, q, xdes, Rdes, dt):
    """One small joint step toward xdes. Refuses a step that drops the wrist."""
    q = np.asarray(q, dtype=float).reshape(7)
    _, T = fk.forward(q)
    error = np.asarray(xdes, dtype=float).reshape(3) - T[:3, 3]
    velocity = TRACK_KP * error
    speed = float(np.linalg.norm(velocity))
    if speed > MAX_LINEAR_SPEED:
        velocity *= MAX_LINEAR_SPEED / speed
    omega = TRACK_KR * np.asarray(calcAngDiff(Rdes, T[:3, :3]), dtype=float).reshape(3)
    turn = float(np.linalg.norm(omega))
    if turn > 1.0:
        omega *= 1.0 / turn
    q_mid = 0.5 * (IK.lower + IK.upper)
    secondary = -0.3 * (q - q_mid)
    if dt <= 1e-3 or dt > 0.1:
        dt = 0.05
    dq = np.asarray(IK_velocity_null(q, velocity, omega, secondary), dtype=float).reshape(7)
    step = dq * dt
    joint_speed = float(np.linalg.norm(dq))
    if joint_speed > MAX_JOINT_SPEED:
        dq *= MAX_JOINT_SPEED / joint_speed
        step = dq * dt
    q_next = np.clip(q + step, IK.lower + 1e-3, IK.upper - 1e-3)
    dq = (q_next - q) / dt
    if link_z_min(fk, q_next) < PLATFORM_Z:
        return q, np.zeros(7), False
    return q_next, dq, True


class BlockTrack:
    """One dynamic block, remembered as an angle around the turntable center.

    The wrist camera loses a block once the hand is low over it. A block on
    the turntable moves on a circle, so its angle and the table's turn rate
    are enough to say where it is while it cannot be seen.
    """

    def __init__(self, center):
        self.center = np.asarray(center, dtype=float).reshape(2)
        self.samples = []  # (time, unwrapped angle, radius, z, arm was slow)
        # Every block on the turntable lies flat on it. The camera height is
        # left out: on the real arm it was up to 24 mm low, which would send
        # the fingertips into the disk.
        self.z = center_height(0)

    @property
    def last_time(self):
        return self.samples[-1][0] if self.samples else -1e9

    def add(self, t, p, steady=True):
        p = np.asarray(p, dtype=float).reshape(3)
        offset = p[:2] - self.center
        angle = float(np.arctan2(offset[1], offset[0]))
        if self.samples:
            if t <= self.samples[-1][0]:
                return
            previous = self.samples[-1][1]
            angle = previous + (angle - previous + np.pi) % (2.0 * np.pi) - np.pi
        self.samples.append((float(t), angle, float(np.linalg.norm(offset)), self.z, bool(steady)))
        self.samples = [s for s in self.samples if t - s[0] <= 5.0]

    def rate(self):
        """Turn rate in rad/s from readings taken while the arm was slow."""
        steady = [s for s in self.samples if s[4]]
        if len(steady) < 5 or steady[-1][0] - steady[0][0] < 1.0:
            return None
        times = np.array([s[0] for s in steady]) - steady[0][0]
        angles = np.array([s[1] for s in steady])
        slope = float(np.polyfit(times, angles, 1)[0])
        if abs(slope) > 0.4:
            return None
        return slope

    def predict(self, t, rate):
        """Block center at time t, carried around the circle at rate."""
        recent = self.samples[-3:]
        angle = float(np.mean([s[1] + rate * (t - s[0]) for s in recent]))
        radius = float(np.mean([s[2] for s in recent]))
        z = float(np.mean([s[3] for s in recent]))
        return np.array([
            self.center[0] + radius * np.cos(angle),
            self.center[1] + radius * np.sin(angle),
            z,
        ])


def table_rate(tracks):
    rates = [r for r in (track.rate() for track in tracks.values()) if r is not None]
    if not rates:
        return None
    return float(np.median(rates))


def reach_window(track, rate, now):
    """(seconds until the block is reachable, seconds until it leaves reach)."""
    enter = None
    for ahead in np.arange(0.0, 24.01, 0.25):
        inside = float(np.linalg.norm(track.predict(now + ahead, rate)[:2])) <= DYN_REACH
        if inside and enter is None:
            enter = float(ahead)
        if enter is not None and not inside:
            return enter, float(ahead)
    if enter is None:
        return None
    return enter, 24.0


def pick_block(tracks, rate, now, skip_until):
    """The block that stays reachable longest. None if nothing is worth chasing."""
    best = None
    for name, track in tracks.items():
        if now - track.last_time > 1.0:
            continue
        if skip_until.get(name, 0.0) > now:
            continue
        window = reach_window(track, rate, now)
        if window is None:
            continue
        enter, leave = window
        if enter > 4.0:
            continue
        usable = leave - max(enter, 2.0)
        if usable < 3.5:
            continue
        distance = float(np.linalg.norm(track.predict(now, rate)[:2]))
        key = (-usable, distance)
        if best is None or key < best[0]:
            best = (key, name)
    return None if best is None else best[1]


def yaw_rotate(R, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R


def yaw_gap(R_to, R_from):
    """Turn about the vertical, in (-pi, pi], that takes R_from onto R_to."""
    gap = float(np.arctan2(R_to[1, 0], R_to[0, 0]) - np.arctan2(R_from[1, 0], R_from[0, 0]))
    return (gap + np.pi) % (2.0 * np.pi) - np.pi


def turn_toward(R_des, R_now, limit):
    """R_des, or the orientation `limit` rad of yaw from R_now on the way to it.

    The orientation error the controllers use is the sine of the angle. It
    fades to nothing as the angle nears half a turn, so a grasp turned far
    from the hand is approached in pieces.
    """
    gap = yaw_gap(R_des, R_now)
    if abs(gap) <= limit:
        return R_des
    return yaw_rotate(R_des, -(gap - np.sign(gap) * limit))


def nearest_half_yaw(R, R_ref):
    """A rectangular block looks the same every 180 degrees, not every 90.

    A quarter turn would put the long side between the fingers, and the
    fingers do not open that far.
    """
    best = R
    best_score = -np.inf
    candidate = R
    for _ in range(2):
        score = float(np.dot(candidate[:, 0], R_ref[:, 0]))
        if score > best_score:
            best, best_score = candidate, score
        candidate = yaw_rotate(candidate, np.pi)
    return best


def nearest_square_yaw(R, R_ref):
    """A cube looks the same every 90 degrees. Take the turn closest to R_ref."""
    best = R
    best_score = -np.inf
    candidate = R
    for _ in range(4):
        score = float(np.dot(candidate[:, 0], R_ref[:, 0]))
        if score > best_score:
            best, best_score = candidate, score
        candidate = rotate_yaw_90(candidate)
    return best


def yaw_along_motion(R, tangent, R_now, q7=None):
    """Grasp turn whose fingers close across the block's direction of travel.

    The fingers close along the hand's y axis. If the block is a little ahead
    of or behind the hand when they shut, it then slides along the finger
    pads instead of being struck by one finger. Two turns do that, half a
    revolution apart. With the wrist joint angle q7 given, the one that
    leaves that joint nearer the middle of its range wins, because the grasp
    keeps turning with the turntable and must not run into the joint stop.
    """
    tangent = np.asarray(tangent, dtype=float).reshape(2)
    yaw_now = float(np.arctan2(R_now[1, 0], R_now[0, 0]))
    best = R
    best_key = None
    candidate = R
    for _ in range(4):
        along = abs(float(np.dot(candidate[:2, 0], tangent)))
        if q7 is None:
            second = float(np.dot(candidate[:, 0], R_now[:, 0]))
        else:
            turn = float(np.arctan2(candidate[1, 0], candidate[0, 0])) - yaw_now
            turn = (turn + np.pi) % (2.0 * np.pi) - np.pi
            # Fingers down: turning the grasp one way turns the wrist joint the other.
            second = -abs(float(q7) - turn)
        key = (round(along, 3), second)
        if best_key is None or key > best_key:
            best, best_key = candidate, key
        candidate = rotate_yaw_90(candidate)
    return best


def chase_down(arm, detector, fk, ik, name, track, rate, R_seen, t_seen, z_goal):
    """Lower onto one block while it keeps moving.

    A joint trajectory to a fixed xy misses a block on the turntable, because
    the disk keeps turning during the move. This sends short impedance steps
    and re-aims every cycle, from the camera while the block is visible and
    from its circle once the hand hides it.
    """
    import rospy
    from core.utils import time_in_seconds

    deadline = time_in_seconds() + 8.0
    q_cmd = np.array(arm.get_positions(), dtype=float).reshape(7)
    last_print = 0.0
    cycles = 0
    no_ik = 0
    last_cycle = time_in_seconds() - 0.05
    while time_in_seconds() < deadline and not rospy.is_shutdown():
        now = time_in_seconds()
        period = float(np.clip(now - last_cycle, 0.03, 0.10))
        last_cycle = now
        cycles += 1
        q = np.array(arm.get_positions(), dtype=float).reshape(7)
        _, T = fk.forward(q)
        ee = T[:3, 3].copy()
        found = read_once(arm, detector, fk)
        if name in found:
            track.add(now, found[name][:3, 3], steady=True)
            R_seen = nearest_square_yaw(
                level_gripper(found[name][:3, :3], YAW_BIAS), yaw_rotate(R_seen, rate * (now - t_seen))
            )
            t_seen = now
        if now - track.last_time > 6.0:
            print("Lost", name, "for too long.")
            break

        aim = track.predict(now + CLOSE_LEAD, rate)
        if float(np.linalg.norm(aim[:2])) > DYN_REACH + 0.01:
            print(name, "left the reachable part of the turntable.")
            break
        Rdes = yaw_rotate(R_seen, rate * (now + CLOSE_LEAD - t_seen))

        aim_error = float(np.linalg.norm(ee[:2] - aim[:2]))
        if now - last_print > 0.5:
            print("descend  hand_z={z:.3f}  aim_error={e:.3f}  flat={f:.3f}  cycles={c}  no_ik={n}".format(
                z=ee[2], e=aim_error, f=float(np.linalg.norm(aim[:2])), c=cycles, n=no_ik
            ))
            last_print = now
        # Close only once the hand is in the block, not above its top face.
        # A centimeter too high lets the fingers shut on empty air.
        low_enough = float(z_goal) - 0.006 <= float(ee[2]) <= float(z_goal) + 0.010
        squared = abs(yaw_gap(Rdes, T[:3, :3])) < 0.12
        if aim_error < 0.008 and low_enough and squared:
            arm.safe_set_joint_positions_velocities(q_cmd, np.zeros(7))
            print("t={:.1f}  Hand at".format(since_start()), np.round(ee, 3), "block at", np.round(track.predict(now, rate), 3))
            return True, Rdes, track.predict(now, rate)

        target = np.array([aim[0], aim[1], float(z_goal)], dtype=float)
        # Do not go down faster than the fingers are lined up. But far out the
        # arm only reaches low, so never hold a height it cannot keep there.
        if aim_error > 0.02:
            reachable = clamp_height(aim[:2], float(ee[2]))
            target[2] = max(target[2], float(ee[2]) if reachable is None else reachable)
        delta = target - ee
        dist = float(np.linalg.norm(delta))
        reach = CHASE_SPEED * period
        if dist > reach:
            target = ee + delta * (reach / dist)

        # Only the arm's own pose as the starting guess. A solution found from
        # a different guess could be a different elbow, far from here.
        q_next, ok = quick_ik(fk, q, pose_matrix(turn_toward(Rdes, T[:3, :3], 0.3), target))
        step = None if not ok else np.asarray(q_next, dtype=float).reshape(7) - q
        if step is None or float(np.linalg.norm(step)) > 0.6:
            no_ik += 1
            arm.safe_set_joint_positions_velocities(q_cmd, np.zeros(7))
            rospy.sleep(0.05)
            continue
        step_norm = float(np.linalg.norm(step))
        if step_norm > 0.18:
            step = step * (0.18 / step_norm)
        dq = step / period
        speed = float(np.linalg.norm(dq))
        if speed > 1.5:
            dq = dq * (1.5 / speed)
            step = dq * period
        q_cmd = q + step
        arm.safe_set_joint_positions_velocities(q_cmd, dq)
        rospy.sleep(0.03)

    _, T = fk.forward(np.array(arm.get_positions(), dtype=float).reshape(7))
    print("Hand stopped at", np.round(T[:3, 3], 3), "block at", np.round(track.predict(time_in_seconds(), rate), 3))
    return False, R_seen, None


def rise(arm, fk, height, seconds=2.5):
    """Straight up with impedance steps, so passing blocks do not hit the fingers."""
    import rospy
    from core.utils import time_in_seconds

    q = np.array(arm.get_positions(), dtype=float).reshape(7)
    _, T = fk.forward(q)
    xdes = np.array([T[0, 3], T[1, 3], float(height)])
    Rdes = T[:3, :3].copy()
    t_end = time_in_seconds() + seconds
    last = time_in_seconds()
    while time_in_seconds() < t_end and not rospy.is_shutdown():
        now = time_in_seconds()
        q = np.array(arm.get_positions(), dtype=float).reshape(7)
        _, T = fk.forward(q)
        if abs(float(T[2, 3]) - xdes[2]) < 0.01:
            break
        q_next, dq, ok = track_step(fk, q, xdes, Rdes, now - last)
        last = now
        if ok:
            arm.safe_set_joint_positions_velocities(q_next, dq)
        rospy.sleep(0.05)


def go_watch(arm, fk, ik, team, tower_top=None, settle=0.5):
    """Put the camera over the near side of the turntable.

    With a tower on the goal pad the hand starts right above it, so the move
    is refused if it would sink toward the tower on the way out.
    """
    watch = np.array([WATCH_XY[team][0], WATCH_XY[team][1], WATCH_Z])
    current = np.array(arm.get_positions(), dtype=float).reshape(7)
    _, T = fk.forward(current)
    if float(np.linalg.norm(T[:3, 3] - watch)) < 0.02:
        return current
    # From the ready pose turned to face the turntable first, so the arm
    # watches in the same plain posture every time. Solved from wherever the
    # arm stood over the tower, the elbow ends up twisted and the wrist joint
    # near its stop, and then it cannot turn with a block.
    turned = READY.copy()
    turned[0] = float(np.arctan2(watch[1], watch[0]))
    turned[6] = READY[6] - turned[0]
    for seed in (turned, current):
        q_watch, ok = solve_pose(ik, watch, np.diag([1.0, -1.0, -1.0]), [seed])
        if not ok:
            continue
        if tower_top is not None:
            path = hand_path(fk, current, q_watch)
            near = np.linalg.norm(path[:, :2] - GOAL_XY[team], axis=1) < 0.09
            if np.any(near & (path[:, 2] < tower_top + 0.035)):
                continue
        if move_to(arm, q_watch, "Moving the camera to the near side of the turntable", settle=settle):
            return q_watch
        return None
    print("Cannot reach the turntable watch pose.")
    return None


def on_turntable(name, p, team):
    """True for a block that rides the turntable.

    Told by where the block is. The disk is 0.305 m in radius, and the pads are
    farther than that from its center.
    """
    return float(np.linalg.norm(np.asarray(p, dtype=float)[:2] - TURNTABLE_XY[team])) <= 0.35


def run_track(arm, detector, fk, ik, team):
    """Follow a turntable block from above for a while, without grasping."""
    if go_watch(arm, fk, ik, team) is None:
        return
    print("Only blocks on the near side can be reached, up to {:.2f} m from the base.".format(DYN_REACH))
    print("Following a dynamic block. Software-stop is the abort.")
    follow_block(arm, detector, fk, ik, team, "track", 25.0, {})
    print("track finished.")


def follow_block(arm, detector, fk, ik, team, mode, duration, memory):
    """Follow a block on the turntable and, in dynamic mode, take it.

    Starts from the watch pose. Returns {"name", "R", "block_z"} with the
    block in the closed gripper, or None when the time ran out. `memory`
    keeps the turntable's turn rate between calls, so only the first call has
    to stop and measure it.
    """
    import rospy
    from core.utils import time_in_seconds

    watch = np.array([WATCH_XY[team][0], WATCH_XY[team][1], WATCH_Z])
    R_down = np.diag([1.0, -1.0, -1.0])
    t_start = time_in_seconds()
    deadline = t_start + duration
    tracks = {}
    skip_until = {}
    rate = float(memory.get("rate", 0.0))
    rate_known = "rate" in memory
    locked = None
    R_seen = R_down
    t_seen = t_start
    yaw_chosen = False
    first_sight = None
    aligned_since = None
    last_t = t_start
    last_print = 0.0
    last_ee = None
    q_cmd = np.array(arm.get_positions(), dtype=float).reshape(7)
    if not rate_known:
        print("Watching the turntable to measure how fast it turns...")

    while time_in_seconds() < deadline and not rospy.is_shutdown():
        now = time_in_seconds()
        dt = now - last_t
        last_t = now
        q = np.array(arm.get_positions(), dtype=float).reshape(7)
        _, T = fk.forward(q)
        ee = T[:3, 3].copy()
        # Camera readings taken while the arm moves fast are smeared by the
        # camera delay. They still say where the block is, but they are left
        # out of the turn-rate estimate.
        ee_speed = 0.0 if last_ee is None or dt <= 1e-3 else float(np.linalg.norm(ee - last_ee)) / dt
        last_ee = ee.copy()
        steady = ee_speed < 0.05

        found = read_once(arm, detector, fk)
        if steady and CAMERA["scale"] == 1.0 and not memory.get("warned"):
            # Every block in the arena lies between 0.225 and 0.275 m.
            odd = [(block, float(H[2, 3])) for block, H in found.items() if not 0.10 <= float(H[2, 3]) <= 0.36]
            if odd:
                memory["warned"] = True
                print("{0} reads z={1:.3f} m. Blocks lie near {2:.3f} m, so the camera's distances are wrong".format(
                    odd[0][0], odd[0][1], center_height(0)
                ))
                print("and its x and y cannot be trusted. Run stack or match with static blocks first:")
                print("the camera is measured on the static pad.")
        for block, H in found.items():
            if not on_turntable(block, H[:3, 3], team):
                continue
            if block not in tracks:
                tracks[block] = BlockTrack(TURNTABLE_XY[team])
            tracks[block].add(now, H[:3, 3], steady=steady)
        for block in list(tracks):
            if now - tracks[block].last_time > 8.0:
                del tracks[block]

        estimate = table_rate(tracks)
        if estimate is not None:
            if not rate_known:
                print("Turntable rate is about {:.3f} rad/s.".format(estimate))
            rate = estimate if not rate_known else 0.8 * rate + 0.2 * estimate
            rate_known = True
            memory["rate"] = rate
        if tracks and first_sight is None:
            first_sight = now
        # Hold still until the rate is measured. Picking a block before that
        # can pick one that is about to leave. Give up waiting after 2.5 s of
        # looking at a block, which is what a stopped turntable looks like.
        if not rate_known and locked is None and (first_sight is None or now - first_sight < 2.5):
            arm.safe_set_joint_positions_velocities(q_cmd, np.zeros(7))
            if now - last_print > 1.0:
                print("waiting to see a dynamic block" if first_sight is None else "measuring the turntable")
                last_print = now
            rospy.sleep(0.05)
            continue

        if locked is not None:
            track = tracks.get(locked)
            window = None if track is None else reach_window(track, rate, now)
            if track is None or now - track.last_time > 6.0:
                print("Lost", locked, ". Looking for another block.")
                locked = None
            elif window is None or window[1] < 2.0:
                print(locked, "is leaving the reachable side. Looking for another block.")
                skip_until[locked] = now + 20.0
                locked = None
            if locked is None:
                aligned_since = None
        if locked is None:
            locked = pick_block(tracks, rate, now, skip_until)
            if locked is not None:
                print("t={:.1f}  Following".format(since_start()), locked)
                yaw_chosen = False

        if locked is None:
            # Nothing worth chasing yet. Go back to where the camera sees the near side.
            q_next, dq, step_ok = track_step(fk, q, watch, R_down, dt)
            if step_ok and float(np.linalg.norm(ee - watch)) > 0.01:
                q_cmd = q_next
                arm.safe_set_joint_positions_velocities(q_next, dq)
            else:
                arm.safe_set_joint_positions_velocities(q_cmd, np.zeros(7))
            if now - last_print > 1.0:
                print("waiting for a block to come around  rate={:.3f}".format(rate))
                last_print = now
            rospy.sleep(0.05)
            continue

        track = tracks[locked]
        p = track.predict(now, rate)
        if locked in found:
            rect = "rect" in locked.lower()
            if rect:
                yaw = long_axis_yaw(found[locked][:3, :3])
                c, s = np.cos(yaw), np.sin(yaw)
                R_flat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                R_block = level_gripper(R_flat, YAW_BIAS)
            else:
                R_block = level_gripper(found[locked][:3, :3], YAW_BIAS)
            if not yaw_chosen:
                if rect:
                    # Only the two turns that keep the long side out of the fingers.
                    R_seen = nearest_half_yaw(R_block, T[:3, :3])
                elif abs(rate) >= 0.01:
                    spoke = p[:2] - TURNTABLE_XY[team]
                    tangent = np.array([-spoke[1], spoke[0]]) / max(float(np.linalg.norm(spoke)), 1e-6)
                    R_seen = yaw_along_motion(R_block, tangent, T[:3, :3], q7=q[6])
                else:
                    R_seen = nearest_square_yaw(R_block, T[:3, :3])
                yaw_chosen = True
            else:
                # Stay with the turn already chosen as the block rotates.
                align = nearest_half_yaw if rect else nearest_square_yaw
                R_seen = align(R_block, yaw_rotate(R_seen, rate * (now - t_seen)))
            t_seen = now
        aim = track.predict(now + HOVER_LEAD, rate)
        Rdes = yaw_rotate(R_seen, rate * (now - t_seen))
        flat = float(np.linalg.norm(aim[:2]))
        if flat > DYN_REACH:
            # Wait for it at the edge of reach.
            aim[:2] = aim[:2] * (DYN_REACH / flat)
        height = clamp_height(aim[:2], command_z(p[2], HOVER_CLEARANCE))
        if height is None:
            arm.safe_set_joint_positions_velocities(q_cmd, np.zeros(7))
            rospy.sleep(0.05)
            continue
        xdes = np.array([aim[0], aim[1], height])
        xy_error = float(np.linalg.norm(ee[:2] - p[:2]))
        inside = float(np.linalg.norm(p[:2])) <= DYN_REACH
        squared = abs(yaw_gap(Rdes, T[:3, :3])) < 0.25

        if mode == "dynamic":
            if inside and xy_error < ALIGN_XY and squared:
                if aligned_since is None:
                    aligned_since = now
                elif now - aligned_since >= ALIGN_HOLD:
                    window = reach_window(track, rate, now)
                    if window is not None and window[1] >= 2.5:
                        print("t={:.1f}  Fingers are above".format(since_start()), locked, "at", np.round(p, 3), ". Descending.")
                        reached, R_grasp, p_at = chase_down(
                            arm, detector, fk, ik, locked, track, rate, R_seen, t_seen, float(p[2])
                        )
                        held = False
                        if reached:
                            close_fingers(arm)
                            # Both fingers must be stopped by the block. One
                            # finger near zero is a corner pinch, not a hold.
                            held = holding(arm)
                            if not held:
                                print("Gripper closed on empty air. Opening.")
                                open_fingers(arm, wait=0.0)
                        if held:
                            # Straight up at once, before the hand goes anywhere:
                            # a block dragged across the turntable slides in the
                            # fingers, and the next block is on its way.
                            _, T_hold = fk.forward(np.array(arm.get_positions(), dtype=float).reshape(7))
                            hand_above_center = float(T_hold[2, 3]) - center_height(0)
                            lift_z = clamp_height(T_hold[:2, 3], float(T_hold[2, 3]) + TURNTABLE_LIFT)
                            if lift_z is not None:
                                rise(arm, fk, lift_z)
                            return {
                                "name": locked,
                                "R": R_grasp,
                                "block_z": float(p_at[2]),
                                "hand_above_center": hand_above_center,
                            }
                        print("Did not get", locked, ". Trying another block.")
                        skip_until[locked] = time_in_seconds() + 10.0
                        locked = None
                        aligned_since = None
                        rise(arm, fk, min(WATCH_Z, float(p[2]) + HOVER_CLEARANCE))
                        q_cmd = np.array(arm.get_positions(), dtype=float).reshape(7)
                        last_t = time_in_seconds()
                        last_ee = None
                        continue
            else:
                aligned_since = None

        q_next, dq, step_ok = track_step(fk, q, xdes, turn_toward(Rdes, T[:3, :3], 0.6), dt)
        if step_ok:
            q_cmd = q_next
            arm.safe_set_joint_positions_velocities(q_next, dq)
        else:
            arm.safe_set_joint_positions_velocities(q_cmd, np.zeros(7))
        if now - last_print > 0.5:
            print(
                "follow  block={name:16s}  xy_error={err:5.3f}  rate={rate:6.3f}  block_xyz={p}".format(
                    name=locked, err=xy_error, rate=rate, p=np.round(p, 3)
                )
            )
            last_print = now
        rospy.sleep(0.05)

    return None


def holding(arm):
    """True when both fingers are stopped by something between them."""
    fingers = np.array(arm.get_gripper_state().get("position", []), dtype=float)
    return fingers.size >= 2 and float(np.min(np.abs(fingers))) >= 0.008


def hand_path(fk, q_from, q_to, samples=21):
    """Where the hand goes during one safe_move_to_position, which is a
    straight line in joint space and so a curve in the room."""
    q_from = np.asarray(q_from, dtype=float).reshape(7)
    q_to = np.asarray(q_to, dtype=float).reshape(7)
    return np.array([
        fk.forward((1.0 - a) * q_from + a * q_to)[1][:3, 3] for a in np.linspace(0.0, 1.0, samples)
    ])


def quickest_pose(ik, fk, position, R, q_from, allowed=None, half_turns=False):
    """Joint angles for `position` with the fingers down, at the turn of R
    the arm reaches soonest.

    A cube can be held, and set on a tower, at any of its four quarter turns.
    A rectangular block can only be turned by half a revolution: a quarter
    turn puts its long side between the fingers. Some turns need the wrist
    to spin most of a revolution, which doubles the time of that move. The
    last joint turns about the line the fingers point along, so that turn is
    a turn of that joint alone and needs no new inverse kinematics.
    `allowed(path)` can reject a move by where the hand would go on the way.
    Returns (q, R) or (None, None).
    """
    q_from = np.asarray(q_from, dtype=float).reshape(7)
    q_solved, R_solved = None, None
    solves = (0, 2) if half_turns else range(4)
    for turn in solves:
        R_try = yaw_rotate(R, turn * np.pi / 2.0)
        for seed in (q_from, READY):
            q, _, ok, _ = ik.inverse(pose_matrix(R_try, position), seed, alpha=0.4)
            if ok:
                q_solved, R_solved = q, R_try
                break
        if q_solved is not None:
            break
    if q_solved is None:
        return None, None

    best = None
    wrist_turns = (-2, 0, 2) if half_turns else range(-3, 4)
    for turn in wrist_turns:
        q = q_solved.copy()
        q[6] += turn * np.pi / 2.0
        if abs(q[6]) > WRIST_LIMIT:
            continue
        if allowed is not None and not allowed(hand_path(fk, q_from, q)):
            continue
        cost = float(np.max(np.abs(q - q_from) / JOINT_SPEED))
        if best is None or cost < best[0]:
            best = (cost, q, turn)
    if best is None:
        return None, None
    _, q, turn = best
    # The fingers point down, so turning the wrist joint one way turns the
    # grasp the other way about the vertical. Check against FK all the same.
    _, T = fk.forward(q)
    R_turn = min(
        (yaw_rotate(R_solved, -turn * np.pi / 2.0), yaw_rotate(R_solved, turn * np.pi / 2.0)),
        key=lambda candidate: float(np.linalg.norm(candidate - T[:3, :3])),
    )
    return q, R_turn


def block_in_hand(arm):
    """How far the held block's center is from the middle of the hand, in
    meters along the hand's y axis, the axis the fingers close along.

    The block is midway between the two fingers. The real gripper moves both
    fingers with one motor, so this is zero there. In the simulator each
    finger has its own motor and the pair slides slowly to one side while it
    holds a block, by up to 1 cm over a carry. Setting the hand, instead of
    the block, on the tower center is what made the first towers crooked.
    """
    fingers = np.array(arm.get_gripper_state().get("position", []), dtype=float)
    if fingers.size < 2:
        return 0.0
    # Finger 1 is on the +y side of the hand.
    return float(np.clip((fingers[0] - fingers[1]) / 2.0, -0.015, 0.015))


def lower_onto_tower(arm, fk, ik, xy, z_to, R, tolerance):
    """Lower a held block onto the goal pad.

    On the real arm this is safe_move_to_touch, so contact ends the move
    without leaving the arm in a reflex state.
    """
    if not on_hardware() or not hasattr(arm, "safe_move_to_touch"):
        return move_straight(arm, fk, ik, xy, z_to, R, "Lowering onto the tower", tolerance)
    xy = np.asarray(xy, dtype=float).reshape(2)
    q_start = np.array(arm.get_positions(), dtype=float).reshape(7)
    _, T = fk.forward(q_start)
    z_from = float(T[2, 3])
    plan = None
    for pieces in (1, 2, 4, 8):
        q_prev, plan = q_start, []
        for z in np.linspace(z_from, z_to, pieces + 1)[1:]:
            q_next, ok = solve_pose(ik, np.array([xy[0], xy[1], z]), R, [q_prev])
            if not ok:
                print("No inverse kinematics at z={:.3f}. Stopping before a sideways move.".format(z))
                return False
            path = hand_path(fk, q_prev, q_next)
            if float(np.max(np.linalg.norm(path[:, :2] - xy, axis=1))) > tolerance:
                plan = None
                break
            plan.append(q_next)
            q_prev = q_next
        if plan is not None:
            break
    if plan is None:
        print("Lowering onto the tower: the hand would leave the vertical line. Stopping.")
        return False
    for q_next in plan:
        print("Lowering onto the tower")
        print("  target joints", np.round(q_next, 3))
        try:
            hit = arm.safe_move_to_touch(q_next, timeout=20.0, threshold=0.02)
        except Exception as error:
            print("Could not lower with the contact move:", error)
            return False
        if hit:
            MOVE["contact"] = True
            after = np.array(arm.get_positions(), dtype=float).reshape(7)
            print("CONTACT at t={t:.1f} s. Lowering onto the tower ended {e:.3f} rad from its target with the block meeting the tower.".format(
                t=since_start(), e=float(np.linalg.norm(after - q_next))
            ))
            return False
        after = np.array(arm.get_positions(), dtype=float).reshape(7)
        if float(np.linalg.norm(after - q_next)) > 0.08:
            print("STOP. Lowering onto the tower did not reach the target.")
            print_arm_status(arm)
            return False
    return True


def move_straight(arm, fk, ik, xy, z_to, R, label, tolerance, settle=STACK_SETTLE):
    """Change height only, in as few moves as keep the hand on the vertical line.

    One move is used when its joint-space path stays within `tolerance` meters
    of the line. Otherwise the height change is cut into 2, 4 or 8 equal moves.
    """
    xy = np.asarray(xy, dtype=float).reshape(2)
    q_start = np.array(arm.get_positions(), dtype=float).reshape(7)
    _, T = fk.forward(q_start)
    z_from = float(T[2, 3])
    plan = None
    for pieces in (1, 2, 4, 8):
        q_prev, plan = q_start, []
        for z in np.linspace(z_from, z_to, pieces + 1)[1:]:
            q_next, ok = solve_pose(ik, np.array([xy[0], xy[1], z]), R, [q_prev])
            if not ok:
                print("No inverse kinematics at z={:.3f}. Stopping before a sideways move.".format(z))
                return False
            path = hand_path(fk, q_prev, q_next)
            if float(np.max(np.linalg.norm(path[:, :2] - xy, axis=1))) > tolerance:
                plan = None
                break
            plan.append(q_next)
            q_prev = q_next
        if plan is not None:
            break
    if plan is None:
        print("{label}: the hand would leave the vertical line. Stopping.".format(label=label))
        return False
    for q_next in plan:
        if not move_to(arm, q_next, label, settle=settle):
            return False
    return True


def tower_heights(level, hand_above_center):
    """Hand heights for the block that becomes number `level` of the tower
    (0 is the one on the pad): where to let go, and where to arrive first."""
    rest_z = PLATFORM_Z + BLOCK_SIZE / 2.0 + BLOCK_SIZE * level
    release_z = rest_z + hand_above_center + STACK_GAP
    return release_z, release_z + STACK_CLEAR


def tower_has_room(level):
    """False once the next block would have to be carried above the arm's reach."""
    return tower_heights(level, GRASP_ABOVE + 0.01)[1] <= TOWER_REACH_Z


def place_on_tower(arm, fk, ik, team, level, hand_above_center, t_start, from_turntable=False, tower=None):
    """Set the held block on top of the tower on the goal pad.

    The block is carried over the tower in one move, lowered straight down,
    let go, and the hand rises straight up. A block from a static pad has
    been lifted already and crosses at that height. A block from the
    turntable climbs on the way, and `from_turntable` makes the move leave
    the turntable upward first.

    Returns (placed, go_on). placed: the block was let go on the tower.
    go_on is False when this script should not move the arm any further.
    """
    from core.utils import time_in_seconds

    goal_xy = GOAL_XY[team]
    R_goal = np.diag([1.0, -1.0, -1.0])
    below_hand = hand_above_center + BLOCK_SIZE / 2.0   # bottom of the held block
    # The next block is placed from where the previous one actually stopped.
    # Nothing else stands above the pad, so a touch is the tower.
    if tower is not None and tower.get("hand_z") is not None:
        release_z = tower["hand_z"] + BLOCK_SIZE
        tower_top = tower["hand_z"] - below_hand + BLOCK_SIZE
        print("Last block stopped with the hand at z={z:.3f}. This one goes {h:.0f} mm higher.".format(
            z=tower["hand_z"], h=BLOCK_SIZE * 1000.0
        ))
    else:
        release_z, _ = tower_heights(level, hand_above_center)
        tower_top = PLATFORM_Z + BLOCK_SIZE * level
    carry_z = release_z + STACK_CLEAR

    def over_tower(leaving_turntable):
        """Joint angles above the tower and the grasp turn, or (None, None)."""
        q_now = np.array(arm.get_positions(), dtype=float).reshape(7)
        _, T = fk.forward(q_now)
        z_start = float(T[2, 3])
        xy_start = T[:2, 3].copy()

        def allowed(path):
            z = path[:, 2]
            if leaving_turntable:
                travel = np.linalg.norm(path[:, :2] - xy_start, axis=1)
                if float(np.min(z)) < z_start - 0.002:
                    return False
                if np.any((z < z_start + TURNTABLE_LIFT) & (travel > 0.04)):
                    return False
            elif float(np.min(z)) < min(z_start, carry_z) - 0.015:
                return False
            # Come to the tower from above, never from the side.
            near = np.linalg.norm(path[:, :2] - goal_xy, axis=1) < 0.10
            return not np.any(near & (z - below_hand < tower_top + 0.015))

        lowest = carry_z if leaving_turntable else max(carry_z, z_start)
        heights = (lowest, lowest + 0.04, lowest + 0.08, TOWER_REACH_Z)
        if isinstance(ik, StaticIK):
            # On a high tower the usual 40 mm hover can be out of reach.
            # Keep the original clearance test over the entire path.
            ceiling = vertical_limit(goal_xy) - 0.002
            heights = [h for h in heights if h <= ceiling]
            if ceiling >= release_z + 0.016:
                heights.append(ceiling)
        for hover_z in heights:
            if hover_z > TOWER_REACH_Z + 1e-6:
                continue
            q, R = quickest_pose(ik, fk, np.array([goal_xy[0], goal_xy[1], hover_z]), R_goal, q_now, allowed=allowed)
            if q is not None:
                return q, R, hover_z
        return None, None, None

    off_before, t_before = block_in_hand(arm), time_in_seconds()
    q_goal, R_place, hover_z = over_tower(from_turntable)
    if q_goal is None and from_turntable:
        # No single move leaves the turntable cleanly. Lift first, as far as
        # the arm reaches out there, and look for a move from that height.
        q_now = np.array(arm.get_positions(), dtype=float).reshape(7)
        _, T = fk.forward(q_now)
        lift_z = clamp_height(T[:2, 3], float(T[2, 3]) + 0.08)
        if lift_z is not None and lift_z >= float(T[2, 3]) + 0.04:
            if move_straight(arm, fk, ik, T[:2, 3], lift_z, T[:3, :3], "Lifting the block off the turntable", 0.02):
                q_goal, R_place, hover_z = over_tower(False)
    if q_goal is None:
        print("No safe move to the tower. Still holding the block.")
        return False, False

    # Put the block, not the hand, over the tower center.
    drop_xy = goal_xy - block_in_hand(arm) * R_place[:2, 1]
    q_goal, ok = solve_pose(ik, np.array([drop_xy[0], drop_xy[1], hover_z]), R_place, [q_goal])
    if not ok:
        print("Inverse kinematics could not reach the goal hover. Still holding the block.")
        return False, False
    if not move_to(arm, q_goal, "Moving above the goal pad", settle=STACK_SETTLE):
        return False, False
    if not holding(arm):
        print("The block was lost on the way to the tower.")
        open_fingers(arm, wait=0.0)
        return False, True
    # Read the fingers again now that the hand is still. If the block has
    # been sliding since the first reading, it will slide a little more
    # before it is let go. Aim for where it will be then.
    off_center = block_in_hand(arm)
    elapsed = time_in_seconds() - t_before
    if elapsed > 2.0:
        slide = float(np.clip((off_center - off_before) / elapsed, -0.0015, 0.0015))
        off_center = float(np.clip(off_center + slide * LOWER_SECONDS, -0.015, 0.015))
    nudge = float(np.linalg.norm(goal_xy - off_center * R_place[:2, 1] - drop_xy))
    drop_xy = goal_xy - off_center * R_place[:2, 1]
    print("Setting block {n} down with the hand at z={z:.3f}, {g:.0f} mm above the pad. It sits {o:.1f} mm off the middle of the hand.".format(
        n=level + 1, z=release_z, g=STACK_GAP * 1000.0, o=off_center * 1000.0
    ))
    lowered = False
    resting = False
    for _ in (1, 2):
        if lower_onto_tower(arm, fk, ik, drop_xy, release_z, R_place, 0.004 + nudge):
            lowered = True
            break
        if MOVE["contact"]:
            _, T = fk.forward(np.array(arm.get_positions(), dtype=float).reshape(7))
            early = float(T[2, 3]) - (release_z - STACK_GAP)
            print("The block touched down with the hand {:.0f} mm above the planned height. Letting go here.".format(
                early * 1000.0
            ))
            resting = True
            break
        print("Lowering stopped short. Retrying from the current height.")
    if not lowered and not resting:
        print("Still holding the block above the tower. Not opening.")
        return False, False
    open_fingers(arm)
    _, T = fk.forward(np.array(arm.get_positions(), dtype=float).reshape(7))
    stopped_z = float(T[2, 3])
    if tower is not None:
        tower["hand_z"] = stopped_z
        print("Recorded hand height z={z:.3f} for the next block.".format(z=stopped_z))
    print("Stacked {n} block(s) on the goal pad, {t:.0f} s since the start.".format(
        n=level + 1, t=time_in_seconds() - t_start
    ))
    if resting and not clear_reflex(arm):
        print("The arm still reports a collision. Stopping here with the gripper open.")
        return True, False
    # Straight up until the fingers are well clear of the tower.
    rise_z = min(stopped_z + STACK_RISE, TOWER_REACH_Z, vertical_limit(drop_xy) - 0.008)
    if rise_z < stopped_z + 0.050:
        print("No room for a clear vertical rise. Stopping above the tower.")
        return True, False
    if not move_straight(arm, fk, ik, drop_xy, rise_z, R_place, "Rising off the tower", 0.006):
        print("Could not rise straight off the tower. Stopping here.")
        return True, False
    return True, True


def camera_xy_measured():
    """True when block x and y can be sent to the arm.

    A scale of 1 needs no extra shift. A short distance reading also needs
    the sideways slope from the scan-height wrist turn.
    """
    if CAMERA["scale"] == 1.0:
        return True
    return float(np.linalg.norm(CAMERA["slope"])) > 0.0 or float(np.linalg.norm(CAMERA["fix"])) > 0.0


def scale_from_ratios(ratios):
    """The camera's distance scale, from read/true ratios of one picture.

    Returns (scale, names, kind). kind is:
      "unknown"  no steady block
      "ok"       the blocks agree with the pad height, so nothing is changed
      "correct"  the blocks agree on a scale well below 1: the picture is
                 being read with the wrong calibration
      "high"     every block reads farther than a block on a pad. The camera
                 is left alone; those blocks are not on the pad
      "no"       the blocks do not agree, and none of the groups is a pad
                 reading. The arm must not move to a grasp

    A cube on the rectangle reads about 0.87 of a pad cube from the scan
    pose, so those share a group. A block on the table reads about 1.5 times
    as far and stays separate. The biggest group is used. Equal sizes: the
    lower ratio, which is the closer block.
    """
    if not ratios:
        return None, [], "unknown"
    items = sorted(ratios.items(), key=lambda item: item[1])
    clusters = []
    for name, ratio in items:
        # 1.30 covers a pad cube and the cube on the rectangle.
        group = [(n, r) for n, r in items if ratio <= r <= ratio * 1.30]
        if group[0][0] != name:
            continue
        clusters.append(group)
    usable = []
    for group in clusters:
        med = float(np.median([r for _, r in group]))
        if med > CAMERA_SCALE_OK[1]:
            continue
        usable.append((group, med))
    if not usable:
        return None, [], "high" if items else "unknown"
    group, med = min(usable, key=lambda item: (-len(item[0]), item[1]))
    names = [n for n, _ in group]
    if med >= CAMERA_SCALE_OK[0] or med >= 0.75:
        return med, names, "ok"
    if med >= 0.30:
        return med, names, "correct"
    return med, names, "no"


def distance_ratios(seen):
    """Read distance over true distance for one picture taken with the hand
    pointing straight down.

    Returns (scale, {name: ratio}, kind, names used). Blocks with a static
    name are used when there are any: a turntable block is at the same
    height, but it moves. See scale_from_ratios for kind.
    """
    ratios = {}
    for name, block in seen.items():
        ratio = block.distance_ratio()
        if ratio is None or not np.isfinite(ratio) or block.n < 3 or block.tilt > np.radians(15.0):
            continue
        ratios[name] = float(ratio)
    static = {name: ratio for name, ratio in ratios.items() if "dynamic" not in name.lower()}
    use = static or ratios
    scale, names, kind = scale_from_ratios(use)
    return scale, use, kind, names





def quarter_turn_pose(arm, detector, fk, aim_xy):
    """Joint angles that turn the hand a quarter turn about the vertical line
    through the camera, at the present height. None when the arm has none."""
    aim_xy = np.asarray(aim_xy, dtype=float).reshape(2)
    aside, _ = camera_in_hand(detector)
    q_1 = np.array(arm.get_positions(), dtype=float).reshape(7)
    _, T_1 = fk.forward(q_1)
    for step in ((-1.0, 1.0) if q_1[6] > 0.0 else (1.0, -1.0)):
        q_seed = q_1.copy()
        q_seed[6] += step * np.pi / 2.0
        if abs(q_seed[6]) > WRIST_LIMIT:
            continue
        _, T = fk.forward(q_seed)
        hand_xy = aim_xy - T[:2, :2] @ aside
        q, ok = quick_ik(fk, q_seed, pose_matrix(T[:3, :3], np.array([hand_xy[0], hand_xy[1], T_1[2, 3]])), iterations=40)
        if ok and abs(q[6]) <= WRIST_LIMIT:
            return q
    return None


def measure_camera(arm, detector, fk, team, seen):
    """Check the camera against the arena on the first scan, and measure it
    when it is wrong. Returns (seen, verdict).

    The blocks in the scan lie on a pad 0.20 m high and the lens height is
    known from the arm, so the distance to each block is known. A camera
    that is right reads that distance, and nothing is changed: verdict "ok".

    Distances that match the pad leave the wrist still. Distances that are
    far too short get one quarter turn at scan height. The sideways shift
    comes from blocks seen both before and after that turn.
    """
    scale, ratios, kind, used = distance_ratios(seen)
    listing = ", ".join(
        "{0} {1:.2f}{2}".format(name, ratio, "" if name in used else " (not used)")
        for name, ratio in sorted(ratios.items())
    )
    if kind == "unknown":
        return seen, "unknown"
    if kind == "high":
        print("No block reads at the pad height (read/true: {0}). Distances left as they are.".format(listing))
        return seen, "ok"
    if kind == "no":
        print("STOP. These distances do not agree, so the camera cannot be measured (read/true: {0}).".format(listing))
        print("Not reaching for a block. Ask the TA to check this computer's camera calibration:")
        print("the calibration file has to match the picture's width and height.")
        return seen, "stop"
    if kind == "ok":
        print("Camera bias: no. Read/true {0}. The wrist is not turned.".format(listing))
        if CAMERA["scale"] == 1.0 and not np.any(CAMERA["slope"]):
            return seen, "ok"
        # Numbers kept from a run when the camera was wrong. It is right now.
        print("Dropping the distance correction kept from an earlier run.")
        CAMERA["scale"] = 1.0
        CAMERA["slope"] = np.zeros(2)
        CAMERA["source"] = "not measured"
        save_camera_fix(team)
        return collect_blocks(arm, detector, fk, seconds=1.0), "ok"

    print("Camera bias: yes. Read/true {0}. A block on the pad should read z near {1:.3f}.".format(
        listing, center_height(0)
    ))
    print("One turn at scan height to measure the sideways error. It is not repeated up close.")
    if scale is None or not CAMERA_SCALE_RANGE[0] <= scale <= CAMERA_SCALE_RANGE[1]:
        print("STOP. A ratio of {0} cannot be corrected.".format(scale))
        return seen, "stop"
    CAMERA["scale"] = scale
    CAMERA["source"] = "measured in this run"
    import rospy
    first = collect_blocks(arm, detector, fk, seconds=0.6)
    aside, _ = camera_in_hand(detector)
    _, T = fk.forward(np.array(arm.get_positions(), dtype=float).reshape(7))
    q_2 = quarter_turn_pose(arm, detector, fk, T[:2, 3] + T[:2, :2] @ aside)
    if q_2 is None or not move_to(arm, q_2, "Turning the wrist once at scan height for the camera", settle=STACK_SETTLE):
        print("Could not take the second picture. Sideways error was not measured.")
        return first, "measured"
    rospy.sleep(LOOK_SETTLE)
    second = collect_blocks(arm, detector, fk, seconds=0.8)
    pairs = []
    for name in sorted(set(first) & set(second)):
        a, b = first[name], second[name]
        if min(a.n, b.n) < 3 or max(a.tilt, b.tilt) > np.radians(20.0):
            continue
        if a.hand_axes is None or b.hand_axes is None or a.distance is None or b.distance is None:
            continue
        distance = 0.5 * (a.distance + b.distance)
        if distance < 0.08:
            continue
        change = np.linalg.solve(b.hand_axes - a.hand_axes, a.p[:2] - b.p[:2])
        if not np.isfinite(change).all():
            continue
        pairs.append((name, change / distance, distance, float(np.linalg.norm(a.p[:2] - b.p[:2]))))
    if len(pairs) < 2:
        print("The second picture did not keep two steady blocks. Sideways error was not measured.")
        return second, "measured"
    middle = np.median(np.array([pair[1] for pair in pairs]), axis=0)
    agree = [float(np.linalg.norm(pair[1] - middle)) * pair[2] <= 0.04 for pair in pairs]
    for pair, good in zip(pairs, agree):
        print("  {name:16s} moved {m:5.1f} mm at scan height{note}".format(
            name=pair[0], m=pair[3] * 1000.0, note="" if good else "  (not used)"
        ))
    if sum(agree) < 2:
        print("The blocks do not agree on the sideways error. Not using it.")
        return second, "measured"
    slope = np.mean(np.array([pair[1] for pair, good in zip(pairs, agree) if good]), axis=0)
    if not np.isfinite(slope).all() or float(np.linalg.norm(slope)) > CAMERA_SLOPE_LIMIT:
        print("A sideways error of {0:.2f} m per meter is not believed.".format(float(np.linalg.norm(slope))))
        return second, "measured"
    CAMERA["slope"] = slope
    save_camera_fix(team)
    print("Sideways error from the high picture: {x:+.3f}, {y:+.3f} m per meter.".format(x=slope[0], y=slope[1]))
    return collect_blocks(arm, detector, fk, seconds=0.6), "measured"


def camera_in_hand(detector):
    """Where the camera is in the hand frame: (x, y) beside the fingers, and
    how far behind the fingertips. The course constants plus whatever this
    script has measured on top of them."""
    H = np.asarray(detector.get_H_ee_camera(), dtype=float).reshape(4, 4)
    return H[:2, 3] + CAMERA["fix"], -float(H[2, 3])


def look_pose(fk, ik, detector, xy, center_z, R_block, q_now, allowed):
    """Joint angles that hold the camera straight above a block, LOOK_DISTANCE
    from its top face, with the fingers square to the block.

    The camera sits a few centimeters beside the fingers, so the hand stands
    that far to one side of the block. Which side depends on the quarter
    turn of the hand; the one the arm reaches soonest is taken. Far out on
    the pad the arm cannot hold the hand that high, and the look is taken
    from as high as it reaches. Returns q, or None.
    """
    xy = np.asarray(xy, dtype=float).reshape(2)
    q_now = np.asarray(q_now, dtype=float).reshape(7)
    aside, behind = camera_in_hand(detector)
    z_want = center_z + BLOCK_SIZE / 2.0 + LOOK_DISTANCE - behind
    z_least = center_z + BLOCK_SIZE / 2.0 + LOOK_DISTANCE_MIN - behind
    # At the far edge the camera can still reach the block when the fingers
    # cannot. Solve directly for the offset lens, without requiring a pose
    # with the fingers over the block first. Stay vertical throughout.
    if isinstance(ik, StaticIK):
        R = np.diag([1.0, -1.0, -1.0])
        hand_xy = xy - R[:2, :2] @ aside
        z = min(z_want, vertical_limit(hand_xy) - 0.007)
        if z >= max(z_least, MIN_COMMAND_Z):
            q, ok = solve_pose(ik, np.r_[hand_xy, z], R, [q_now, READY])
            if ok and abs(q[6]) <= WRIST_LIMIT and (allowed is None or allowed(hand_path(fk, q_now, q))):
                return q
    # One full solve with the fingers over the block. Every candidate below
    # is that pose with the last joint turned and the hand moved a few
    # centimeters, which a few Newton steps reach.
    z_first = clamp_height(xy, z_want)
    if z_first is None:
        return None
    q_first = None
    for seed in (q_now, READY):
        q, _, ok, _ = ik.inverse(pose_matrix(R_block, np.array([xy[0], xy[1], z_first])), seed, alpha=0.4)
        if ok:
            q_first = np.asarray(q, dtype=float).reshape(7)
            break
    if q_first is None:
        return None

    best = None
    for turn in range(-3, 4):
        q_seed = q_first.copy()
        q_seed[6] += turn * np.pi / 2.0
        if abs(q_seed[6]) > WRIST_LIMIT:
            continue
        _, T = fk.forward(q_seed)
        hand_xy = xy - T[:2, :2] @ aside
        z = clamp_height(hand_xy, z_want)
        if z is None or z < z_least:
            continue
        q, ok = quick_ik(fk, q_seed, pose_matrix(T[:3, :3], np.array([hand_xy[0], hand_xy[1], z])), iterations=40)
        if not ok or abs(q[6]) > WRIST_LIMIT:
            continue
        if allowed is not None and not allowed(hand_path(fk, q_now, q)):
            continue
        # A second of arm time is worth 5 cm of height.
        cost = float(np.max(np.abs(q - q_now) / JOINT_SPEED)) / 0.15 + 20.0 * (z_want - z)
        if best is None or cost < best[0]:
            best = (cost, q)
    return None if best is None else best[1]


def look_at(arm, detector, fk, name, near_xy, max_shift=0.08, seconds=None):
    """Read one block with the arm still. Returns its Seen, or None.

    max_shift is how far the reading may sit from near_xy. None keeps the
    reading however far it moved.
    """
    import rospy

    rospy.sleep(LOOK_SETTLE)
    block = collect_blocks(arm, detector, fk, seconds=LOOK_SECONDS if seconds is None else seconds).get(name)
    if block is None or block.n < 3:
        return None
    shift = float(np.linalg.norm(block.p[:2] - np.asarray(near_xy, dtype=float).reshape(2)))
    if max_shift is not None and shift > max_shift:
        print("{0} reads {1:.0f} mm from where it was expected. Not using that reading.".format(name, shift * 1000.0))
        return None
    return block





def inspect_block(arm, detector, fk, ik, team, target, state):
    """Look at one static cube from straight above it, before it is taken.

    Returns (xy, R) for the grasp, or "stop" when a move failed.
    """
    name = target.name
    center_z = center_height(target.level)
    xy = target.xy()
    R_block = level_gripper(target.R, YAW_BIAS)
    # A steady scan with nominal camera scale needs no additional trip.
    # Keep the close look for noisy, edge-of-reach or corrected readings.
    steady = (state.get("nominal") and target.n >= 5 and target.spread <= 0.006
              and target.tilt <= np.radians(12.0))
    room = vertical_limit(xy + [0.015, 0.0]) >= center_z + GRASP_ABOVE + GRASP_LIFT[team] + STACK_APPROACH + 0.006
    if steady and room and not state.get("look_always") and not state.get("edge_view"):
        print("{name} is at x={x:.3f} y={y:.3f} from the scan, yaw {yaw:+.1f} deg.".format(
            name=name, x=xy[0], y=xy[1], yaw=np.degrees(target.yaw)
        ))
        return xy, R_block
    for attempt in (1, 2):
        q_now = np.array(arm.get_positions(), dtype=float).reshape(7)
        _, T = fk.forward(q_now)
        # The hand must not sink below where it will look from on the way:
        # the tower and the other blocks are below it.
        floor = min(float(T[2, 3]), center_z + 0.12) - 0.02
        q_look = look_pose(
            fk, ik, detector, xy, center_z, R_block, q_now,
            allowed=lambda path: float(np.min(path[:, 2])) >= floor,
        )
        if q_look is None:
            print("The arm cannot hold the camera over {0}. Going by the last reading.".format(name))
            break
        if not move_to(arm, q_look, "Moving the camera over {0} for a closer look".format(name), settle=STACK_SETTLE):
            return "stop"
        shift_limit = 0.20 if state.get("wide") and not camera_xy_measured() else 0.08
        block = look_at(arm, detector, fk, name, xy, max_shift=shift_limit)
        if block is None:
            print("{0} is not in view from above it. Going by the last reading.".format(name))
            break
        state["calibrated"] = True
        state["saw"] = True
        off = float(np.linalg.norm(block.p[:2] - xy))
        xy = block.p[:2].copy()
        R_block = level_gripper(block.R, YAW_BIAS)
        print("{name} is at x={x:.3f} y={y:.3f}, {d:.0f} mm from where the camera was aimed, yaw {yaw:+.1f} deg.".format(
            name=name, x=xy[0], y=xy[1], d=off * 1000.0, yaw=np.degrees(block.yaw)
        ))
        if off <= LOOK_AGAIN:
            break
        if attempt == 1:
            print("That is far from the middle of the picture. Looking once more from above it.")
    return xy, R_block


def reach_down(arm, fk, ik, xy, grasp_z, R_block, half_turns=False, approach=STACK_APPROACH):
    """Bring the open fingers down around a block: over it, then straight down.

    Not one move from the look pose. safe_move_to_position goes straight in
    joint space, and from 24 cm up that path is still 6 mm to one side when
    the fingertips reach the top of the block. The open fingers pass the
    block with 15 mm to spare, and the camera error uses part of that.

    Returns the hand rotation at the grasp. None when a move failed (MOVE
    says whether it was contact), and "unreachable" when the arm has no way
    to get over the block, in which case it has not moved.
    """
    q_now = np.array(arm.get_positions(), dtype=float).reshape(7)
    _, T = fk.forward(q_now)
    hover_z = grasp_z + approach
    floor = min(float(T[2, 3]), hover_z) - 0.02
    q_hover, R = quickest_pose(
        ik, fk, np.array([xy[0], xy[1], hover_z]), R_block, q_now,
        allowed=lambda path: float(np.min(path[:, 2])) >= floor,
        half_turns=half_turns,
    )
    if q_hover is None:
        return "unreachable"
    # Do not spend a move on a hover without a valid grasp underneath.
    if not solve_pose(ik, np.r_[xy, grasp_z], R, [q_hover])[1]:
        return "unreachable"
    if not move_to(arm, q_hover, "Moving over the block", settle=STACK_SETTLE):
        return None
    if not move_straight(arm, fk, ik, xy, grasp_z, R, "Down onto the block", 0.006):
        return None
    return R


def rise_off_contact(arm, fk, ik, xy, z, R):
    """Lift the open hand after it has touched something.

    The straight rise is tried first. If it does not start, the contact
    move is used once.
    """
    if move_straight(arm, fk, ik, xy, z, R, "Rising off the contact", 0.02):
        return True
    if not on_hardware() or not hasattr(arm, "safe_move_to_touch"):
        return False
    q_now = np.array(arm.get_positions(), dtype=float).reshape(7)
    _, T = fk.forward(q_now)
    q_up, _ = quickest_pose(
        ik, fk, np.array([float(T[0, 3]), float(T[1, 3]), z]), T[:3, :3], q_now,
        allowed=lambda path: float(np.min(path[:, 2])) >= float(T[2, 3]) - 0.01,
    )
    if q_up is None:
        print("No pose for rising off the contact.")
        return False
    print("The straight rise did not start. Rising with the contact move.")
    try:
        arm.safe_move_to_touch(q_up, timeout=15.0, threshold=0.05)
    except Exception as error:
        print("Could not rise:", error)
        return False
    if touched(arm) and not clear_reflex(arm):
        return False
    _, T = fk.forward(np.array(arm.get_positions(), dtype=float).reshape(7))
    if float(T[2, 3]) < z - 0.03:
        print("The arm is still at z={0:.3f} after the rise.".format(float(T[2, 3])))
        print_arm_status(arm)
        return False
    print("Rose to z={0:.3f}.".format(float(T[2, 3])))
    return True


def take_static(arm, detector, fk, ik, team, target, tower_level, state):
    """Pick one cube off the static pad and lift it.

    The hand looks at the cube from above, comes down to the height that
    belongs to the cube's level and closes. When it closes on nothing and
    the cube was taken to be on the rectangular block, it goes down one
    block height and closes again, so a wrong level costs seconds and not
    the cube.

    Returns (outcome, hand_above_center). outcome is "held", "missed" (look
    again and go on) or "stop" (this script should not move the arm further).
    state["raised"] collects cubes found higher than their level, and
    state["skip"] cubes the arm cannot get over.
    """
    name = target.name
    state["saw"] = False
    found = inspect_block(arm, detector, fk, ik, team, target, state)
    if found == "stop":
        return "stop", None
    xy, R_block = found
    if not camera_xy_measured() and not state.get("saw"):
        print("Not grasping {0}. It was not seen from above, and its sideways error is unknown.".format(name))
        state["skip"].add(name)
        return "missed", None
    off_pad = float(np.linalg.norm(np.asarray(xy, dtype=float).reshape(2) - STATIC_XY[team]))
    if off_pad > PAD_RADIUS:
        print("{0} is {1:.0f} mm from the pad center. Not grasping it.".format(name, off_pad * 1000.0))
        state["skip"].add(name)
        return "missed", None

    # Keep the normal correction unless it would make a vertical pickup
    # impossible. Only use an unshifted edge position after a fresh close look.
    level = target.level
    grasp_z = grasp_height(center_height(level)) + GRASP_LIFT[team]
    shifted = xy + np.array([0.015, 0.0])
    approach = STACK_APPROACH
    if vertical_limit(shifted) >= grasp_z + approach + 0.006:
        xy = shifted
    elif state.get("saw") and camera_xy_measured():
        # A top cube can clear the rectangle with a 50 mm vertical lift.
        # A block on the pad still needs the full approach clearance.
        approach = min(approach, vertical_limit(xy) - 0.006 - grasp_z)
        print("Edge grasp: using the new close reading without the 15 mm shift.")
    else:
        approach = 0.0
    if approach < (0.050 if level else STACK_APPROACH) or np.linalg.norm(xy - STATIC_XY[team]) > PAD_RADIUS:
        print("No clear vertical approach for", name, "- trying another block.")
        state["skip"].add(name)
        return "missed", None
    print("Grasp x={:.3f} y={:.3f}, clearance {:.0f} mm at t={:.1f} s.".format(
        xy[0], xy[1], 1000.0 * approach, since_start()), flush=True)

    R = None
    held = False
    while level >= 0:
        # Height comes from the pad, not the camera. A low camera reading
        # would drive the palm into the block or the table.
        grasp_z = grasp_height(center_height(level)) + GRASP_LIFT.get(team, 0.0)
        if R is None:
            R = reach_down(arm, fk, ik, xy, grasp_z, R_block, half_turns=not target.is_cube(), approach=approach)
            if isinstance(R, str):
                print("Cannot get the hand over", name, ". Leaving it.")
                state["skip"].add(name)
                return "missed", None
            arrived = R is not None
        else:
            arrived = move_straight(arm, fk, ik, xy, grasp_z, R, "Down one more block height", 0.006)
        if not arrived:
            if not MOVE["contact"]:
                print("Descent stopped. The gripper stays open.")
                return "stop", None
            # Something is higher than this level allows for. Next time the
            # cube is taken to be one block up.
            print("The hand touched something on the way down to", name, ".")
            state["raised"].add(name)
            if not clear_reflex(arm):
                return "stop", None
            q_now = np.array(arm.get_positions(), dtype=float).reshape(7)
            _, T = fk.forward(q_now)
            up = min(float(T[2, 3]) + 0.10, SCAN_Z)
            if not rise_off_contact(arm, fk, ik, T[:2, 3], up, T[:3, :3]):
                return "stop", None
            return "missed", None
        close_fingers(arm)
        if holding(arm):
            held = True
            break
        print("Nothing between the fingers at {:.3f} m.".format(grasp_z))
        open_fingers(arm)
        if approach < STACK_APPROACH:
            # An uncertain edge grasp is not a reason to descend another level.
            state["skip"].add(name)
            break
        level -= 1

    if not held:
        print("Did not get", name, ". Looking again.")
        if not move_straight(arm, fk, ik, xy, grasp_z + approach, R, "Rising without a block", 0.02):
            return "stop", None
        return "missed", None

    # How far the hand is above the center of the block it is holding.
    _, T = fk.forward(np.array(arm.get_positions(), dtype=float).reshape(7))
    hand_above_center = float(T[2, 3]) - center_height(level)
    # Lift to the height the block will cross the room at, so that it
    # reaches the tower from the side and above, never from below.
    carry_z = max(grasp_z + approach, min(vertical_limit(xy) - 0.006,
                                          vertical_limit(GOAL_XY[team]) - 0.002,
                                          tower_heights(tower_level, hand_above_center)[1]))
    if not move_straight(arm, fk, ik, xy, carry_z, R, "Lifting the block", 0.02):
        print("Could not lift straight up. Stopping with the gripper closed.")
        return "stop", None
    if not holding(arm):
        print(name, "slipped out during the lift. Looking again.")
        open_fingers(arm, wait=0.0)
        return "missed", None
    return "held", hand_above_center


def blue_edge_view(arm, detector, fk, ik):
    """Look farther out from 4 cm higher, without changing the grasp frame."""
    aside, _ = camera_in_hand(detector)
    a = np.radians(8.0)
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, 0.0, s], [0.0, -1.0, 0.0], [s, 0.0, -c]])
    # Intersect the optical axis with the plane halfway between the tag heights.
    height = SCAN_Z + 0.04
    aim = STATIC_XY["blue"] + np.array([0.033, 0.0])
    xy = aim - np.array([aside[0] / c + (height - 0.275) * s / c, -aside[1]])
    q0 = np.asarray(arm.get_positions(), dtype=float).reshape(7)
    q, ok = solve_pose(ik, np.r_[xy, height], R, [q0, READY])
    if not ok or abs(q[6]) > WRIST_LIMIT or not path_is_clear(fk, q0, q):
        return None
    path = hand_path(fk, q0, q)
    if np.min(path[:, 2]) < min(path[0, 2], height) - 0.005:
        return None
    return q


def stack_static(arm, detector, fk, ik, team, q_scan, t_start, count, deadline=None, tower=None):
    """Move up to `count` static cubes onto the goal pad, one on the other.

    After each block is set down the camera goes back over the static pad
    and looks again before the next grasp. A block that was underneath
    another one is only visible then. Two empty pictures in a row end it.
    Each cube is also looked at from right above before it is taken.

    Returns (blocks on the tower, go_on). go_on is False when the arm
    stopped somewhere this script should not move it from.
    """
    import rospy
    from core.utils import time_in_seconds

    if tower is None:
        tower = {"hand_z": None}
    state = {"calibrated": False, "tries": 0, "raised": set(), "skip": set(), "camera": False, "look_always": False, "wide": False}
    queue = []
    level = 0
    misses = 0
    at_scan = True
    empty_looks = 0
    while level < count and misses < 8 and not rospy.is_shutdown():
        if deadline is not None and time_in_seconds() > deadline - 45.0:
            print("Out of time for another static block.")
            break
        if not queue:
            if not at_scan:
                # On blue, switch views for the third block. If empty, try
                # the other view once. Calibrate from a vertical view only.
                edge = (team == "blue" and state.get("nominal") and
                        ((level >= 2) != (empty_looks > 0)))
                alternate = blue_edge_view(arm, detector, fk, ik) if edge else None
                state["edge_view"] = alternate is not None
                q_view = alternate if alternate is not None else q_scan
                label = "Blue far edge: higher scan (+40 mm)" if alternate is not None else "Moving the camera over the static pad"
                q_now = np.asarray(arm.get_positions(), dtype=float).reshape(7)
                if np.linalg.norm(q_now - q_view) > 0.008 and not move_to(arm, q_view, label, settle=STACK_SETTLE):
                    return level, False
            at_scan = True
            rospy.sleep(LOOK_SETTLE)
            seen = collect_blocks(arm, detector, fk, seconds=0.7)
            print_blocks(seen, team)
            if not state["camera"]:
                seen, verdict = measure_camera(arm, detector, fk, team, seen)
                if verdict == "stop":
                    return level, False
                state["camera"] = verdict != "unknown"
                state["nominal"] = (verdict == "ok" and CAMERA["scale"] == 1.0
                                    and not np.any(CAMERA["slope"]) and not np.any(CAMERA["fix"]))
                if verdict in ("measured", "scaled"):
                    state["look_always"] = True
                    state["wide"] = verdict == "scaled"
                    print_blocks(seen, team)
            if camera_xy_measured():
                state["wide"] = False
            nearby = static_candidates(seen, team, state["raised"], wide=state["wide"])
            # Skipping an unreachable top cube does not uncover its support.
            queue = [s for s in nearby if s.name not in state["skip"] and not (
                s.rect and any(c.level > 0 and np.linalg.norm(c.xy() - s.xy()) < 0.07 for c in nearby)
            )]
            if not queue:
                empty_looks += 1
                if empty_looks < 2:
                    print("Nothing in this picture. Looking at the static pad once more.")
                    at_scan = False
                    continue
                print("No cube left on the static pad.")
                break
            empty_looks = 0
            print("Order:", ", ".join(
                "{0} ({1})".format(s.name, "on the pad" if s.level == 0 else "on another block") for s in queue
            ))
        at_scan = False
        target = queue.pop(0)
        if tower["hand_z"] is not None:
            next_hover_min = tower["hand_z"] + BLOCK_SIZE + 0.016
            if next_hover_min > vertical_limit(GOAL_XY[team]) - 0.002:
                print("No room above the next layer. Stopping before picking another block.")
                return level, False
        print("Block {n} of the stack is {name} at {p}".format(
            n=level + 1, name=target.name, p=np.round(target.xy(), 3)
        ))

        outcome, hand_above_center = take_static(arm, detector, fk, ik, team, target, level, state)
        if outcome == "stop":
            return level, False
        if outcome == "missed":
            # The fingers may have pushed the blocks around. Start from a fresh picture.
            misses += 1
            queue = []
            at_scan = False
            continue
        misses = 0

        placed, go_on = place_on_tower(arm, fk, ik, team, level, hand_above_center, t_start, tower=tower)
        if not placed:
            if not go_on:
                return level, False
        else:
            level += 1
            if not go_on:
                # The block is already down. A failed rise used to end the run
                # here, so the arm never went back to the static pad.
                if touched(arm) and not clear_reflex(arm):
                    print("The arm still reports a collision. Not going back to the static pad.")
                    return level, False
                q_now = np.array(arm.get_positions(), dtype=float).reshape(7)
                _, T = fk.forward(q_now)
                up = min(tower["hand_z"] + STACK_RISE, TOWER_REACH_Z, vertical_limit(T[:2, 3]) - 0.008)
                if up < tower["hand_z"] + 0.050 or up <= float(T[2, 3]):
                    return level, False
                print("Rising did not finish. Trying once more.")
                if not move_straight(arm, fk, ik, T[:2, 3], up, T[:3, :3], "Rising off the tower", 0.006):
                    print("Rise failed. No sideways move.")
                    return level, False
        # The next block is chosen from a new picture over the static pad.
        queue = []
        at_scan = False
    return level, True


def run_stack(arm, detector, fk, ik, team, q_scan, t_start, count=MAX_STACK):
    """Stack static cubes on the goal pad. Returns how many are on it."""
    from core.utils import time_in_seconds

    level, _ = stack_static(arm, detector, fk, ik, team, q_scan, t_start, count)
    print("stack finished with {n} block(s) on the goal pad in {t:.0f} s.".format(
        n=level, t=time_in_seconds() - t_start
    ))
    return level


def run_match(arm, detector, fk, ik, team, q_scan, t_start, static_count, dynamic_count=None, turntable=False):
    """Stack the static blocks. The turntable runs only when turntable is set.

    Returns (blocks on the tower, how many came off the turntable).
    """
    import rospy
    from core.utils import time_in_seconds

    level, go_on = 0, True
    tower = {"hand_z": None}
    if static_count > 0:
        level, go_on = stack_static(arm, detector, fk, ik, team, q_scan, t_start, static_count, tower=tower)
        print("Static part: {n} block(s) on the tower after {t:.0f} s.".format(
            n=level, t=time_in_seconds() - t_start
        ))
    static_level = level
    if not turntable or not go_on:
        print("match finished with {n} block(s) on the tower in {t:.0f} s.".format(
            n=level, t=time_in_seconds() - t_start
        ))
        return level, 0
    print("Static blocks are done. Starting the turntable.")
    memory = {}
    missed = 0
    while go_on and not rospy.is_shutdown():
        if dynamic_count is not None and level - static_level >= dynamic_count:
            break
        if not tower_has_room(level):
            print("The tower is as high as the arm can reach.")
            break
        if tower.get("hand_z") is not None:
            watched_top = tower["hand_z"] - GRASP_ABOVE
        else:
            watched_top = PLATFORM_Z + BLOCK_SIZE * level
        if go_watch(arm, fk, ik, team, tower_top=watched_top, settle=STACK_SETTLE) is None:
            break
        grasp = follow_block(arm, detector, fk, ik, team, "dynamic", 45.0, memory)
        if grasp is None:
            missed += 1
            print("No block taken from the turntable this time.")
            if missed >= 2:
                print("No more blocks coming into reach.")
                break
            continue
        missed = 0
        hand_above_center = float(np.clip(grasp["hand_above_center"], -0.01, 0.02))
        _, T = fk.forward(np.array(arm.get_positions(), dtype=float).reshape(7))
        lifted = float(T[2, 3]) - (center_height(0) + hand_above_center)
        placed, go_on = place_on_tower(
            arm, fk, ik, team, level, hand_above_center, t_start,
            from_turntable=lifted < 0.04, tower=tower,
        )
        if placed:
            level += 1

    print("match finished with {n} block(s) on the tower, {d} of them from the turntable, in {t:.0f} s.".format(
        n=level, d=level - static_level, t=time_in_seconds() - t_start
    ))
    return level, level - static_level


def run_hover(arm, detector, fk, ik, team):
    """Scan the static pad, then look at the first cube from above it. No grasp."""
    seen = collect_blocks(arm, detector, fk, seconds=1.5)
    print_blocks(seen, team)
    seen, verdict = measure_camera(arm, detector, fk, team, seen)
    if verdict == "stop":
        return
    if verdict in ("measured", "scaled"):
        print_blocks(seen, team)
    wide = verdict == "scaled"
    queue = static_candidates(seen, team, wide=wide)
    if not queue:
        print("No cube on the static pad.")
        return
    target = queue[0]
    print("Looking at {name} at {p}".format(name=target.name, p=np.round(target.xy(), 3)))
    state = {"calibrated": False, "tries": 0, "raised": set(), "skip": set(), "look_always": verdict in ("measured", "scaled"), "wide": wide}
    found = inspect_block(arm, detector, fk, ik, team, target, state)
    if found == "stop":
        print("hover stopped before the look was finished.")
        return
    xy, _ = found
    print("hover finished. {name} is at x={x:.3f} y={y:.3f}. The camera, not the fingers, is above it.".format(
        name=target.name, x=xy[0], y=xy[1]
    ))


def quiet_cameras(detector):
    """Stop the detector's picture subscriptions. This script reads block
    poses only.

    ObjectDetector also subscribes to three camera image streams and copies
    every frame, in this process. In the simulator that work made each arm
    move about a second slower. Block detections arrive on other topics and
    are not touched. Nothing happens if the detector has no such fields.
    """
    for field in ("camera_software_sub", "mid_depth_sub", "mid_rgb_sub"):
        subscriber = getattr(detector, field, None)
        try:
            if subscriber is not None:
                subscriber.unregister()
        except Exception as error:
            print("Could not close", field, ":", error)


def run_on_robot(mode, static_count=MAX_STACK):
    import rospy
    from core.interfaces import ArmController, ObjectDetector
    from core.utils import time_in_seconds

    rospy.init_node("final_hardware_test")
    if not rospy.has_param("team"):
        raise SystemExit(
            "ROS parameter 'team' is not set. "
            "Launch with team:=red or team:=blue before starting this script."
        )
    team = rospy.get_param("team")
    if team not in STATIC_XY:
        raise SystemExit("team must be red or blue, got {0}".format(team))

    arm = ArmController()
    detector = ObjectDetector()
    # Course start pose. READY is only a numerical seed for IK.
    start_position = np.array([-0.01779206, -0.76012354, 0.01978261, -2.34205014, 0.02984053, 1.54119353, 0.75344866])
    arm.safe_move_to_position(start_position) # on your mark!

    print("\n****************")
    if team == 'blue':
        print("** BLUE TEAM  **")
    else:
        print("**  RED TEAM  **")
    print("****************")
    input("\nWaiting for start... Press ENTER to begin!\n") # get set!
    print("Go!\n") # go!
    t_start = time_in_seconds()
    CLOCK["t0"] = t_start
    fk = FK()
    ik = StaticIK(max_steps=64) if mode in ("match", "pick", "stack") else IK(max_steps=400)
    print("Mode", mode, "team", team, "static pad", STATIC_XY[team], "goal pad", GOAL_XY[team])
    load_camera_fix(team)
    quiet_cameras(detector)
    if touched(arm):
        print("The arm is still in the collision state an earlier run left it in.")
        if not clear_reflex(arm):
            print("It did not clear. Release it with the user stop, or ask the TA, and start again.")
            return

    # Opening takes seconds, so it is skipped when the hand is open already.
    fingers = np.array(arm.get_gripper_state().get("position", []), dtype=float)
    if fingers.size < 2 or float(np.min(fingers)) < 0.037:
        open_fingers(arm, wait=0.0)
    if mode == "track":
        run_track(arm, detector, fk, ik, team)
        return
    if mode == "dynamic":
        _, taken = run_match(arm, detector, fk, ik, team, None, t_start, 0, dynamic_count=1, turntable=True)
        print("dynamic finished with the block on the goal pad." if taken else
              "dynamic stopped without a block on the goal pad. The lines above say where.")
        return
    if mode == "match" and static_count == 0:
        run_match(arm, detector, fk, ik, team, None, t_start, 0)
        return

    # The camera, not the fingers, goes over the middle of the pad, so that
    # blocks near every edge of the pad are inside the picture.
    R_down = np.diag([1.0, -1.0, -1.0])
    H_ee_cam = np.asarray(detector.get_H_ee_camera(), dtype=float).reshape(4, 4)
    scan_xy = STATIC_XY[team] - R_down[:2, :2] @ H_ee_cam[:2, 3]
    q_scan, ok = solve_pose(
        ik,
        np.array([scan_xy[0], scan_xy[1], SCAN_Z]),
        R_down,
        [np.array(arm.get_positions(), dtype=float).reshape(7), READY],
    )
    if not ok:
        raise SystemExit("Could not solve the camera pose over the static pad.")
    if not move_to(arm, q_scan, "Moving the camera over the static pad"):
        return

    if mode == "stack":
        run_stack(arm, detector, fk, ik, team, q_scan, t_start)
    elif mode == "match":
        run_match(arm, detector, fk, ik, team, q_scan, t_start, static_count)
    elif mode == "pick":
        level, _ = stack_static(arm, detector, fk, ik, team, q_scan, t_start, 1)
        print("pick finished with the block on the goal pad." if level else
              "pick stopped without a block on the goal pad. The lines above say where.")
    elif mode == "look":
        print("Holding still. Printing three camera readings.")
        rospy.sleep(LOOK_SETTLE)
        for _ in range(3):
            seen = collect_blocks(arm, detector, fk, seconds=1.5)
            print_blocks(seen, team)
            scale, ratios, kind, used = distance_ratios(seen)
            if kind != "unknown":
                note = {
                    "ok": "",
                    "correct": "CAMERA DISTANCES ARE WRONG; pick, stack and match measure and correct this.",
                    "no": "The blocks do not agree. pick will not reach for one.",
                    "high": "Nothing reads at the pad height.",
                }.get(kind, "")
                print("Read/true distance, 1.00 when the camera is right: {0}. {1}".format(
                    ", ".join(
                        "{0} {1:.2f}{2}".format(name, ratio, "" if name in used else " (not used)")
                        for name, ratio in sorted(ratios.items())
                    ),
                    note
                ))
            print("Cubes that would be taken:", ", ".join(
                "{0} ({1})".format(s.name, "on the pad" if s.level == 0 else "on another block")
                for s in static_candidates(seen, team)
            ) or "none")
        print("look finished. The arm is still over the pad.")
    elif mode == "hover":
        rospy.sleep(LOOK_SETTLE)
        run_hover(arm, detector, fk, ik, team)


def main():
    modes = ("check", "look", "hover", "pick", "stack", "match", "track", "dynamic")
    mode = sys.argv[1] if len(sys.argv) > 1 else "look"
    if mode not in modes:
        raise SystemExit("usage: python3 labs/final/final.py [{0}]".format("|".join(modes)))
    # Match is static only. An optional number limits the stack.
    static_count = 12
    if mode == "match" and len(sys.argv) > 2:
        if sys.argv[2] not in [str(n) for n in range(MAX_STACK + 1)]:
            raise SystemExit("usage: python3 labs/final/final.py match [0-{0}]".format(MAX_STACK))
        static_count = int(sys.argv[2])
    if mode == "check":
        run_check()
    else:
        run_on_robot(mode, static_count)


if __name__ == "__main__":
    main()
