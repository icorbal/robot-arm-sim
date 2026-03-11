# Robot Arm Simulator (RASim)

MuJoCo-based 7-DOF robot arm simulator with a REST API. Part of the Robot Arm project — works with [Robot Arm Services (RAServ)](https://github.com/icorbal/robot-arm-services) for LLM-driven task planning.

## Overview

Simulates a Franka Panda-like arm with a parallel-jaw gripper on a tabletop workspace. Handles inverse kinematics, physics simulation, scene management, and stereo camera rendering. Exposes a REST API for external control.

**Stages:**
- **1a:** Simulation + scene state API (complete)
- **1b:** Stereo camera vision — two "snake eye" cameras on the gripper for 3D perception (current)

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

### Stereo Camera Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/eye/left` | Left camera PNG (query: `width`, `height`) |
| GET | `/eye/right` | Right camera PNG |
| GET | `/eye/params` | Camera intrinsics + extrinsics (both cameras) |
| GET | `/eye` | Legacy single center camera |

### Interaction Zone Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/interaction-zone` | Current zone bounds |
| GET | `/interaction-zone/check` | Runtime check — are all props inside? |
| POST | `/interaction-zone` | Set/clear zone bounds |

### Perception Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/snapshot` | On-demand stereo capture at current arm position (no movement). Returns base64 images + camera params + scene state + IZ check |
| POST | `/observe` | Multi-view observation: visit multiple poses, capture image + camera params at each |

### Command Types (POST /execute)

```json
{"commands": [
  {"type": "move_to", "position": [0.5, 0.0, 0.55], "rotation": [0, 0, 0]},
  {"type": "grip_close"},
  {"type": "grip_open"},
  {"type": "place", "position": [0.5, 0.0, 0.55], "target_top_z": 0.42},
  {"type": "retract"},
  {"type": "observe", "pose": "center"}
]}
```

## Stereo Camera System

Two cameras ("snake eyes") mounted on the gripper base:

| Property | Value |
|----------|-------|
| Baseline | 20cm (±0.10m along gripper Y) |
| FOV | 60° vertical |
| Default render | 1024×768 |
| Disparity axis | Vertical (v-coordinate) |

The cameras provide the raw imagery for RAServ's LLM-based perception pipeline. Objects shift vertically between left/right views due to the vertical baseline.

## Interaction Zone

A visible green rectangle on the table surface defines the safe interaction area — the region visible by **both** stereo cameras **and** reachable by the arm.

- Default bounds: `[0.13, 0.88, -0.30, 0.30]` (x_min, x_max, y_min, y_max)
- Computed from camera frustum intersection with 2cm safety margin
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
  interaction_zone: [0.13, 0.88, -0.30, 0.30]  # camera ∩ arm ∩ margin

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
│   ├── sim.py       # Simulation engine — lifecycle, cameras, snapshots, IZ checks
│   ├── arm.py       # Arm controller — Jacobian IK, L-shaped motion, observe poses
│   ├── scene.py     # Scene management — MJCF generation, interaction zone visualization
│   └── api.py       # FastAPI REST endpoints
├── models/
│   └── panda_arm.xml  # MuJoCo MJCF model (arm + gripper + stereo cameras + table)
├── configs/
│   ├── panda.yaml     # Arm config (joints, IK, motion)
│   └── scenes/
│       └── blocks.yaml  # Default scene — colored blocks with interaction zone
├── tests/
│   └── test_observe.py
├── run.py
└── requirements.txt
```

## Motion Control

- **L-shaped trajectories** — Lateral moves >3cm lift to safe height first
- **Safe transit** — Mandatory retract after every placement
- **Damped Jacobian IK** — Position primary, orientation as nullspace bias
- **Observation poses** — center, left, right for multi-view perception

## License

MIT
