English | [日本語](README.ja.md)

# Autonomous Tumor Palpation on ROS 2

A robot system that finds a tumor on a skin phantom (a gel skin model with an embedded tumor model) with a wrist camera, measures its shape, and pinches it with a robotic hand. The goal is to pinch the tumor with the whole surface of the tactile sensor touching it, the condition that a palpation AI from earlier research needs to work.

The grasp comes from a geometric formula, corrected by a reinforcement learning policy trained in simulation (MuJoCo). Arm motions are planned with MoveIt 2, choosing a wrist orientation that does not hit the table.

The system is built on ROS 2 (Jazzy). It is part of my bachelor's thesis research at Iwata Lab, Waseda University.



https://github.com/user-attachments/assets/3c6f295b-3646-4c7b-ad2b-2c7e4d32788b



**Hardware**
- Arm: UFACTORY xArm7
- Hand: a custom palpation hand built in the lab (16 serial servos). It pinches the tumor with two fingers: one with a vision-based tactile sensor and one with a vibrator
- Camera: Intel RealSense D405, mounted on the wrist


## What the robot does
<img src="docs/flow_en.png" width="860" alt="Start exam, measure pose, position arm, measure shape, grasp pose, grasp, palpation AI">

This repository covers steps 2 to 6. The palpation AI in step 7 comes from earlier research and is not included.

Not shown in the figure:
- In step 3, the wrist also turns so the fingers line up with the tumor's short axis
- In step 4, if the skin is tilted, the hand tilts to face it and measures again
- In step 6, the hand goes straight down along the skin normal, pinches, holds, releases, and lifts

All arm motions are planned by MoveIt 2, which checks for collisions with the table and rejects paths with sudden joint flips.

## Grasp correction trained in simulation
<img src="https://raw.githubusercontent.com/Tkaki-W/mujoco_residual/master/results/m1_oblique_closed.png" width="360" alt="The tactile sensor finger and the vibrator finger pinching a tumor in MuJoCo">

The tactile sensor touches the tumor with a soft gel surface, and the center of the gel has to land on the tumor. The grasp is first computed by a geometric formula that assumes the tumor is a sphere: from the measured height *R* and radius *r*, it gives how far each finger slides and rolls, and where the arm puts the hand. This works for most round tumors, but on elongated (ellipsoidal) tumors the gel touches with only one edge.

<img src="docs/rl_robot.png" width="680" alt="On the robot: the sphere formula gives a base grasp and the actor adds a correction">

So a policy learns only the **residual**, a small correction added to the formula's grasp (hand position in 3 axes and the roll of each finger). It sees the same depth profiles across the tumor that the real camera measures. It was trained with PPO in MuJoCo, using the hand's CAD meshes and noise matched to the real D405.

| Simulation | Formula only | Formula + policy |
|---|---|---|
| Random ellipsoids (150) | 33% | 92% |
| Random spheres (150) | 92% | 96% |
| Most elongated test phantom (2.5:1), 50 trials | 0% | 98% |
| Deepest test phantom (25 mm sphere, 75% buried), 50 trials | 16% | 100% |

Over all 8 phantom shapes used for testing, the policy succeeded in 96 to 100% of the trials.

These are simulation results. To run the robot with the formula alone, use `ros2 run palpation_task task_node --ros-args -p rl:=false`.

The formula, training setup and results: [mujoco_residual](https://github.com/Tkaki-W/mujoco_residual)

## System design

### Nodes
<img src="docs/node_graph.png" width="860" alt="palpation_task calls the perception, planner, hand and MoveIt nodes; joint states become tf">

`palpation_task` is the client that runs the steps above in order. Each step is a ROS 2 service or action, so a step can be tested or replaced on its own.

### Coordinate frames (tf2)
The whole robot is one tf tree, which converts the tumor position seen by the camera into the arm's coordinates. The mounting positions of the camera and the hand are calibrated by measurement (eye-in-hand calibration with a ChArUco board, 2.0 mm average variation).

### Choosing the wrist orientation
To pinch across the tumor's short axis, the wrist can point either way: θ or θ + 180°.
Near the table or on a curved surface, often only one of them works. For both, the task node asks MoveIt for a collision-free path that turns the wrist and an IK solution above the tumor. If both work, it takes the one that turns the joints less.

<img src="docs/rviz.png" width="600" alt="The MoveIt 2 model of the xArm7 with the hand, and the table, in RViz">

The robot model in MoveIt 2 and the table used for collision checks, shown in RViz. The blue finger carries the tactile sensor, the orange one the vibrator.

## Packages (`ws/src/`)
| Package | What it does |
|---|---|
| `palpation_interfaces` | msg, srv and action types shared by the nodes |
| `palpation_perception` | tumor detection and shape measurement (YOLOv8 + depth; weights included in `models/`); camera input over TCP or the official RealSense node |
| `palpation_planner` | grasp computation from the measured shape (analytic model plus a residual PPO policy trained in MuJoCo that corrects it; on by default, `use_policy`) |
| `hand_driver` | C++ (rclcpp) driver for the hand's servos: services, a pinch action and `joint_states` |
| `palpation_description` | URDF of the xArm7, hand and D405, and the mounting values (`extrinsics.yaml`) |
| `palpation_moveit_config` | MoveIt 2 setup for the arm with the hand and camera attached |
| `palpation_bringup` | one launch file for everything; `arm:=` and `hand:=` switch the arm and hand on and off |
| `palpation_task` | the task node that runs the steps in order |

## Setup
Developed on Windows 11 + WSL2 (Ubuntu 24.04) with Docker Engine; native Ubuntu is not tested yet. Everything runs inside one Docker container, and YOLO runs on the CPU.

1. Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) in WSL Ubuntu (not Docker Desktop)
2. Pass the hand's USB-serial device to WSL with usbipd (PowerShell as administrator):
   `usbipd bind --busid <ID>` then `usbipd attach --wsl --busid <ID>`
   (the port is set in `hand_driver/config/hand_driver.yaml`; use the name under `/dev/serial/by-id/`)
3. Build and start the container
   ```
   cd docker
   docker compose build
   docker compose up -d
   docker compose exec ros bash      # run this for each new terminal
   ```
4. Inside the container: `cd /ws && colcon build --symlink-install && source install/setup.bash`
5. Calibrate the camera mount (once, and again whenever the camera is remounted):
   print `ws/tools/charuco_7x5_20mm_A4.pdf` at 100% and stick it on a flat, rigid board on the table. Start the arm with MoveIt and the camera (`bringup.launch.py arm:=true robot_ip:=<xArm IP>`), place the camera 15 to 20 cm above the board, then run
   ```
   python3 /ws/tools/hand_eye_calib.py --auto
   ```
   The arm visits tilted and twisted poses around the board (Enter before each move). Answer `y` at the end to write the result to `extrinsics.yaml`; the old file is kept as `.bak`.
6. Calibrate the hand mount (after step 5, and whenever the hand is remounted): lay the phantom flat, restart the launch file with the arm and the hand, then run
   ```
   python3 /ws/tools/calib_hand.py           # jog the gel's center to the tumor top with the keyboard, then Enter
   python3 /ws/tools/calib_hand.py --check   # check: moves the gel's center to 5 mm above the top
   ```
   Restart the launch file after each calibration to load the new values.

**Camera under WSL**: the D405 stream drops out through usbipd, so on WSL the camera is read on Windows by `windows/rs_sender.py` (`pip install pyrealsense2 numpy`, then `python windows\rs_sender.py`; 1280x720 at 15 fps to 127.0.0.1:5005) and sent to the container over TCP (`driver:=tcp`, the default of `bringup.launch.py`). On native Ubuntu, use the official RealSense node (`driver:=official`). Both publish the same topics.

**If the hand does not connect**: turn on the hand's power first, then attach the USB device (`usbipd attach --wsl --busid <ID>`), then start the launch file. After the hand's power is turned off and on, the USB device disconnects and the servos lose torque, so attach it again and restart the launch file. `--auto-attach` reattaches the device to WSL, but the container may still not see it; restart the container in that case.

## Run
Two terminals. `palpation_task` waits for Enter between steps, so it runs on its own.
```
ros2 launch palpation_bringup bringup.launch.py arm:=true robot_ip:=<xArm IP>   # camera, perception, planner, hand, arm, MoveIt, rviz
ros2 run palpation_task task_node
```
Before starting, move the arm (for example with the xArm web UI) so the camera looks down at the phantom from 15 to 20 cm; the robot then moves to 120 mm above the tumor by itself. The large arm motions are shown in rviz first and run only after you press Enter (`s` + Enter cancels). **The small moves that re-center the camera and the final lift run without asking.** The arm is limited to 10% of its joint speed; keep the xArm's emergency stop within reach.

Launch arguments of `bringup.launch.py`:

| Argument | Default | Meaning |
|---|---|---|
| `arm` | `false` | start the arm driver and MoveIt. Without `robot_ip`, a simulated arm |
| `robot_ip` | (empty) | the xArm's IP address |
| `hand` | `true` | connect to the real hand (the fingers move as soon as it starts) |
| `driver` | `tcp` | camera input: `tcp` (WSL) or `official` (native Ubuntu) |
| `rviz` | `true` | show rviz |
| `teleop` | `false` | move the real hand's joints with sliders (only without the arm) |
| `octomap` | `false` | with the arm, also treat the camera's point cloud as obstacles |

`task_node` uses the arm if MoveIt is running. Without the arm, it skips the arm motions and asks you to bring the phantom to the fingers (force it with `--ros-args -p arm:=false`).

## Repository layout
```
docker/     Dockerfile and compose.yaml
docs/       figures (1_ to 6_ are older system diagrams in Japanese)
windows/    rs_sender.py for the camera under WSL
ws/src/     ROS 2 packages
ws/tools/   hand_eye_calib.py (camera mount) and calib_hand.py (hand mount)
```
