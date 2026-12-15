# Sim to real

The program reached the final round of the MEAM 5200 pick-and-place competition and finished second. The scored tower was three cubes. A cube--rectangle--cube stack was completed in practice and was not on the sheet, because the match clock had already stopped.

Gazebo and the course camera agree with the drawing. The pads are at x = 0.562 m and the block heights read near 0.225 m and 0.275 m. A grasp there closes on the full face, about 50.8 mm between the fingers.

The four lab robots do not share that camera. After the hardware sessions, Robot 1 and Robot 4 were the ones whose converted x, y, z landed on the blocks. Robot 2 and Robot 3 were not. Robot 3 was measured: distances came out at about 0.42 of the true distance, so a block on the pad was reported near z = 0.45 m, and the sideways error at the scan was 10 to 20 cm. Robot 2 was in the same class of camera. The numbers below are the changes that followed, in the order they were made.

## Before 3 December

A few sessions on the real arm were only to get one `final.py` onto the lab computer. The stack did not change.

## 3 December, Robot 1

The camera xyz was in the right place: z between about 0.20 m and 0.29 m, and the block over the pad. The fingers still did not close on the face.

Change: grasp height comes from the pad. A cube on the pad is commanded at 0.225 m plus a small clearance. A cube on another block is 0.050 m higher. Camera z is not the hand height. Using it either pressed the palm into the block or closed the fingers in the air.

## 9 December, Robot 3

The same scene read at about 0.42 of the true distance. Heights were 0.43 m to 0.50 m. The sideways error was 10 to 20 cm at the scan and still several centimetres up close. Moving the camera onto the reported xy did not remove it. The error stays in the camera frame.

A wrist turn up close lost the block: it left the picture. A wrist turn at scan height still saw the block.

Change: on the first scan, compare the reported distance with the known pad height. If the ratio is near 1, do not turn the wrist. If the ratios agree and are far below 1, scale the reading and turn the wrist once, at scan height, to fit the sideways slope. Do not turn again up close.

## 11 December, Robot 4

Robot 4, like Robot 1, had usable camera xyz. A pick placed a block on the goal. The next stack still assumed an empty pad and drove into that block.

Change: on the real arm the descent is `safe_move_to_touch`. The hand height at release is stored. The next block is released 50 mm above that height. One `match` starts from an empty goal. Do not run pick and then stack.

## 12 December, competition robots

Robot 3 was blue and Robot 4 was red, the same arms as the final. Both grippers stopped near 36 mm instead of 51 mm, so the cube was caught on a corner. Red stalled for 15.2 s, which means a block was in the fingers. Blue returned in about 2 s, which means it was not. The fingers sat on the side of the cube closer to the base.

A release at x = 0.562 m fell off the inner edge of the goal. Moving that one x to 0.662 m put the block on the pad, but still toward the edge. The camera, aimed at 0.562 m, stopped short of the static pad and could not see the blocks that were left.

Changes, used for both colors because the two pads line up:

- Static pad and goal pad at x = 0.712 m, which is the middle of the 0.25 m top.
- y moved 30 mm toward the turntable. Red static is (0.712, -0.139) and red goal is (0.712, 0.199). Blue flips the sign of y.
- Every grasp is 5 mm higher than the first pad formula. Blue is another 5 mm higher. The palm stays below the top face of the cube.
- Before the fingers close, x is increased by 15 mm so the hand meets the middle of the cube. If that pose cannot be reached, and a close look has already succeeded, the 15 mm is dropped.
- The scan height is 0.50 m. At 0.58 m the arm cannot hold the camera over x = 0.71 m.

## 13 December, competition

The red top cube at about (0.742, -0.212) m could not be hovered at 0.36 m after the 15 mm shift. The reachable height there was about 0.30 m. The blue third cube sat at the edge of the picture.

Changes in the file that ran that day:

- An unreachable hover is rejected before the slow inverse-kinematics search. A successful close look may use the unshifted point, with a shorter approach on a top cube.
- A scan that is already tight can skip the second close look. Sampling at the pad is 0.7 s.
- After two blue blocks, the next look can be 40 mm higher, tilted 8 degrees, aimed 33 mm farther out. The grasp stays vertical.
- A rectangle under a cube that is still within 70 mm is left until that cube is gone.
- After a release the hand must be able to rise 50 mm before it is allowed to move sideways.

## What the final still gets wrong

The constant camera shift is not a calibration. Robot 1 and Robot 4 were close enough that cubes stacked. Robot 2 and Robot 3 were not, and a single 15 mm number does not describe a sideways error that grows with distance.

The rectangle is 101.6 mm on the long side and 50.8 mm on the short side. The gripper opens about 80 mm, so only the short side fits. The knockout rounds still closed on the long side. That is the main reason the cube, rectangle, cube tower was not a scored stack. The yaw has to be checked on a real rectangle: a face grasp stalls near 51 mm. Anything else is the long side, and the wrist has to turn 90 degrees from that yaw.
