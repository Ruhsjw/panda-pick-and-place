# Panda pick and place

A Franka Emika Panda pick-and-place program for the MEAM 5200 final.
It stacks static cubes on the goal pad. The same file runs in Gazebo and on the real arm.
`final.py` is the version used in the knockout rounds.

The team reached the final round and finished second. The tallest tower that was scored was three cubes. A cube, then a rectangular block, then another cube was also built, and was not scored because time ran out.

The course workspace supplies forward kinematics, inverse kinematics, and `ArmController`.
This repository is the match script, the hardware logs, and the record of what changed between simulation and the robots.

## Videos

Simulation, four static blocks, one tower:

https://github.com/Ruhsjw/panda-pick-and-place/blob/main/videos/sim-four-static-blocks.mp4

Real robot, three cubes. This is the stack from the final round, where the team placed second.

https://github.com/Ruhsjw/panda-pick-and-place/blob/main/videos/real-three-cubes.mp4

Original copies, if the files above are slow to open:

- Simulation: https://drive.google.com/file/d/1w2wYG5L0N_Ua8f7yjPX1aKoxAiHtPvYC/view
- Real robot: https://drive.google.com/file/d/1UibVeBGtvD0XNMO7v-veZOd_V9g9JncW/view

## Pictures

The arena on a competition robot. The turntable is behind the arm. A cube is already on the goal pad.

![Competition robot, goal pad, and turntable](images/competition-arena.jpg)

The static pad, with one cube sitting on another. The blue pad beside it is the other team's side.

![Static pad on the real robot](images/static-pad.jpg)

A grasp that missed the center. The fingers are on the side of the cube closer to the base. The competition code shifts the hand 15 mm farther out in x before it closes.

![Gripper on the near side of a block](images/grasp-off-center.jpg)

## What it does

```bash
python3 final.py match
```

The arm moves to the start pose, prints the team banner, and waits for Enter.
It then stacks every static block it can still see and stops. It does not go to the turntable.
`match 2` still stops after two static blocks.

Grasp height comes from the pad: 0.240 m for a red cube on the pad, 0.290 m for a red cube on another block.
Blue is 5 mm higher. The camera z is only used to tell those two cases apart.
On the real arm the hand is also shifted +15 mm in x so the fingers meet the middle of the cube.

## Logs

| File | What it is |
| --- | --- |
| `logs/2026-12-03-robot1.txt` | Robot 1. Camera xyz near the pad. Fingers missed the face. |
| `logs/2026-12-09-robot3.txt` | Robot 3. Distances about 0.42 of truth. |
| `logs/2026-12-09-robot3-b.txt` | Robot 3, same day, a later run. |
| `logs/2026-12-09-robot3-c.txt` | Robot 3. The high wrist turn saw the block. |
| `logs/2026-12-11-robot4.txt` | Robot 4. A pick and then a stack collided. |
| `logs/2026-12-12-robot3-blue.txt` | Robot 3, blue, on a competition arm. |
| `logs/2026-12-12-robot4-red.txt` | Robot 4, red, before the goal x change. |
| `logs/2026-12-12-robot4-red-adjusted.txt` | Robot 4 after the goal x was moved out. |
| `logs/2026-12-13-competition-notes.txt` | Notes from the competition-day code changes. |

Robot 1 and Robot 4 produced camera x, y, z that sat on the pads. Robot 2 and Robot 3 did not. The notes in `docs/sim-to-real.md` say what was changed because of that.

## Run

This file is meant to be dropped in as `labs/final/final.py` inside the course workspace, after `interface_final.launch` with `team:=red` or `team:=blue`.

```bash
python3 final.py match
```
