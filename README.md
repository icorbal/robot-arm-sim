# Robot Arm Simulator (RASim)

MuJoCo-based 7-DOF robot arm simulator with a REST API. Part of the Robot Arm project — works with [Robot Arm Services (RAServ)](https://github.com/icorbal/robot-arm-services) for LLM-driven task planning.

## Overview

Simulates a Franka Panda-like arm with a parallel-jaw gripper on a tabletop workspace. Handles inverse kinematics, physics simulation, scene management, and camera rendering. Exposes a REST API for external control.

> **Prompt:** *"Put the red box on top of the blue box"*

![RASim — red box on blue box](docs/resources/robot-arm-sim-sample.gif)

## Quick Start

```bash
git clone https://github.com/icorbal/robot-arm-sim.git
cd robot-arm-sim
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run (defaults: port 8100, blocks scene)
MUJOCO_GL=egl python run.py
```

## Usage

```bash
# Default configuration
MUJOCO_GL=egl python run.py

# Custom scene and port
python run.py --port 8100 --scene configs/scenes/blocks.yaml --arm configs/panda.yaml

# With MuJoCo viewer (requires display)
python run.py --visualize

# Debug logging
python run.py --log-level DEBUG
```

**Tested on:** Raspberry Pi 5 (arm64) — ~28k MuJoCo steps/sec, no issues.

## REST API

Default: `http://localhost:8100`

### Core Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/version` | Git commit + timestamp |
| GET | `/scene-state` | Full sim state (arm, props, workspace, interaction zone) |
| POST | `/execute` | Execute gripper commands sequentially |
| POST | `/scene/reset` | Reset to initial scene config |
| POST | `/scene/load` | Load a new scene dynamically |

### Camera Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/eye` | End-effector camera PNG (query: `width`, `height`) |
| GET | `/eye/params` | Camera intrinsics + extrinsics |
| GET | `/snapshot` | On-demand capture at current position (no movement) |
| POST | `/observe` | Multi-pose observation: visit named poses, capture image + camera params at each |
| POST | `/observe/targeted` | Targeted observation: aim camera at a specific 3D point, capture left/right high-res views |

### Interaction Zone Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/interaction-zone` | Current zone bounds |
| GET | `/interaction-zone/check` | Runtime check — are all props inside? |
| POST | `/interaction-zone` | Set/clear zone bounds |

### Command Types (POST /execute)

```json
{"commands": [
  {"type": "move_to", "position": [0.5, 0.0, 0.55], "rotation": [0, 0, 0]},
  {"type": "grip_close"},
  {"type": "grip_open"},
  {"type": "place", "position": [0.5, 0.0, 0.55], "target_top_z": 0.42},
  {"type": "retract"},
  {"type": "observe", "pose": "left"}
]}
```

### POST /observe

Standard multi-pose observation. Arm moves to each named pose and captures an image.

```bash
curl -X POST http://localhost:8100/observe \
  -H "Content-Type: application/json" \
  -d '{"poses": ["left", "right"], "width": 640, "height": 480}'
```

### POST /observe/targeted

Targeted observation: computes observation poses that aim the camera at a specific 3D point. Returns high-res left/right views for precise triangulation.

```bash
curl -X POST http://localhost:8100/observe/targeted \
  -H "Content-Type: application/json" \
  -d '{"target": [0.3, 0.05, 0.45], "width": 1024, "height": 768}'
```

## Camera System

A single camera mounted on the gripper base:

| Property | Value |
|----------|-------|
| FOV | 60° vertical |
| Default render | 640×480 (scan), 1024×768 (targeted) |
| Mount | Centered on gripper base, looking forward |

### Observation Poses

For 3D perception, the arm moves to **observation poses** to capture the scene from multiple viewpoints:

| Pose | Joint config | Camera position | Use |
|------|-------------|----------------|-----|
| center | `[0, -0.6, 0, -1.2, 0, 2.4, 0]` | [0.11, 0.00, 0.80] | Scene overview |
| left | `[0.5, -0.6, -0.8, -1.2, 0, 2.4, 0]` | [0.12, -0.10, 0.77] | Left viewpoint |
| right | `[-0.5, -0.6, 0.8, -1.2, 0, 2.4, 0]` | [0.12, 0.10, 0.77] | Right viewpoint |

- **Baseline**: ~19cm between left/right poses
- **Angular separation**: ~23°
- **All poses physics-verified** with gravity compensation (not FK-only)

### Targeted Observation

Given a 3D target point, the arm computes custom left/right poses that aim the camera directly at that point:
- j1 (base rotation) adjusted for lateral aim: `j1 = target_y / 0.49`
- Left/right offset: `j1 ± 0.5` with `j3` compensation to maintain aim
- Same ~19cm baseline regardless of target location
- Used for sub-cm accuracy when the standard scan isn't precise enough

### Gravity Compensation

PD position actuators have significant steady-state error under gravity. The arm applies gravity compensation each step by copying `qfrc_bias` to `qfrc_applied` for all arm joint DOFs. This ensures joints track their targets accurately (< 0.001 rad error for joints 1-5).

## Interaction Zone

A visible green rectangle on the table surface defines the safe interaction area — visible from the observation poses **and** reachable by the arm.

- Default bounds: `[0.19, 0.88, -0.37, 0.37]` (x_min, x_max, y_min, y_max)
- Computed from camera frustum intersection across all observation poses
- Scene loading **rejects** props placed outside the zone
- Runtime checks detect objects that slide/fall outside during execution

## Coordinate System

- **X axis:** Forward/backward (towards/away from arm base)
- **Y axis:** Left/right
- **Z axis:** Up/down (gravity is -Z)
- **Table surface:** Z = 0.42m
- **Arm base:** Origin (0, 0) on the table surface

## Scene Configuration

```yaml
scene:
  name: "my_scene"
  description: "Custom tabletop scene"

workspace:
  bounds: [0.1, 0.9, -0.4, 0.4]    # arm reachable area
  surface_height: 0.42
  interaction_zone: [0.19, 0.88, -0.37, 0.37]  # camera ∩ arm ∩ margin

props:
  - id: "red_box"
    type: "box"                # box | sphere | cylinder
    color: [1, 0, 0, 1]       # RGBA
    color_name: "red"
    size: [0.03, 0.03, 0.03]  # half-extents (box), [radius] (sphere), [radius, half-height] (cylinder)
    position: [0.5, 0.0, 0.45]
    rotation: [0.0, 0.0, 0.4] # euler [roll, pitch, yaw] radians (optional)
    mass: 0.1
```

## Project Structure

```
robot-arm-sim/
├── src/
│   ├── sim.py       # Simulation engine — lifecycle, camera, snapshots, IZ checks
│   ├── arm.py       # Arm controller — IK, motion, observation poses, gravity comp
│   ├── scene.py     # Scene management — MJCF generation, IZ visualization
│   └── api.py       # FastAPI REST endpoints
├── models/
│   └── panda_arm.xml  # MuJoCo MJCF model (arm + gripper + camera + table)
├── configs/
│   ├── panda.yaml     # Arm config (joints, IK, motion)
│   └── scenes/
│       └── blocks.yaml  # Default scene — colored blocks
├── tests/
│   └── test_observe.py
├── run.py
└── requirements.txt
```

## Motion Control

- **L-shaped trajectories** — Lateral moves >3cm lift to safe height first
- **Safe transit** — Mandatory retract after every placement
- **Damped Jacobian IK** — Position primary, orientation as nullspace bias
- **Observation poses** — center, left, right for multi-pose perception
- **Targeted poses** — dynamically computed for specific object close-ups

## AI Disclaimer

This project was built with significant AI assistance (architecture, code, docs). Human-directed, AI-implemented.

## License

MIT
