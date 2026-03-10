# Robot Arm Simulator (RASim)

MuJoCo-based 7-DOF robot arm simulator with a REST API. Part of the Robot Arm project — works with [Robot Arm Services (RAServ)](https://github.com/icorbal/robot-arm-services) for LLM-driven task planning.

## Overview

Simulates a Franka Panda-like arm with a parallel-jaw gripper on a tabletop workspace. Handles inverse kinematics, physics simulation, and scene management. Exposes a REST API for external control.

**Stage 1a** (current): Simulation-only, controlled via scene state data (no cameras).

## Quick Start

```bash
# Clone and set up
git clone https://github.com/icorbal/robot-arm-sim.git
cd robot-arm-sim
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run (defaults: port 8100, blocks scene)
python run.py
```

## Usage

```bash
# Default configuration
python run.py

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

### GET /health
```json
{"status": "ok"}
```

### GET /version

Returns the service version (git commit hash and timestamp).

```json
{"service": "rasim", "commit": "f118bca", "committed": "2026-03-10 16:00:00 +0100"}
```

### GET /scene-state

Returns the full simulation state — arm pose, all props, workspace bounds.

```json
{
  "arm": {
    "gripper_pos": [0.5, 0.0, 0.56],
    "gripper_rot": [0.0, 0.0, 0.0],
    "grip_open": true,
    "joint_positions": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
  },
  "props": [
    {
      "id": "blue_box",
      "type": "box",
      "color": "blue",
      "pos": [0.5, -0.15, 0.45],
      "rot": [0.0, 0.0, 0.0],
      "size": [0.03, 0.03, 0.03]
    }
  ],
  "workspace": {
    "bounds": [0.1, 0.9, -0.4, 0.4],
    "surface_height": 0.42
  }
}
```

### POST /execute

Execute gripper commands sequentially. Returns execution results + final scene state.

```json
{
  "commands": [
    {"type": "move_to", "position": [0.5, 0.0, 0.55]},
    {"type": "grip_close"},
    {"type": "move_to", "position": [0.5, 0.0, 0.65]},
    {"type": "grip_open"}
  ]
}
```

**Command types:**
- `move_to` — Move gripper to `[x, y, z]` (optional `rotation` as `[r, p, y]`)
- `grip_open` — Open parallel-jaw gripper
- `grip_close` — Close parallel-jaw gripper
- `place` — Smart placement: provide `position` and `target_top_z`. The simulator calculates safe release height, lowers precisely, opens the gripper gently, and retracts. Always prefer this over manual lower + grip_open sequences.
- `retract` — Retract arm to a safe transit position above the workspace

### POST /scene/reset

Reset scene to initial configuration (reloads from config file).

### POST /scene/load

Load a new scene dynamically:

```json
{
  "name": "custom_scene",
  "props": [
    {
      "id": "my_box",
      "type": "box",
      "color": [1, 0, 0, 1],
      "color_name": "red",
      "size": [0.03, 0.03, 0.03],
      "position": [0.5, 0.0, 0.45],
      "rotation": [0.0, 0.0, 0.5],
      "mass": 0.1
    }
  ]
}
```

## Coordinate System

- **X axis:** Forward/backward (towards/away from arm base)
- **Y axis:** Left/right
- **Z axis:** Up/down (gravity is -Z)
- **Table surface:** Z = 0.42m
- **Arm base:** Origin (0, 0) on the table surface

## Project Structure

```
robot-arm-sim/
├── src/
│   ├── sim.py       # Simulation engine — lifecycle, command execution
│   ├── arm.py       # Arm controller — damped Jacobian IK, L-shaped motion, safe transit
│   ├── scene.py     # Scene/prop management — dynamic MJCF generation with rotation support
│   └── api.py       # FastAPI REST endpoints (incl. /version)
├── models/
│   └── panda_arm.xml  # MuJoCo MJCF model (7-DOF arm + gripper + table)
├── configs/
│   ├── panda.yaml     # Arm config (joint limits, IK params, actuators)
│   └── scenes/
│       └── blocks.yaml  # Default scene — colored blocks on table
├── run.py             # Entry point
└── requirements.txt
```

## Scene Configuration

Define props (manipulable objects) in YAML:

```yaml
scene:
  name: "my_scene"
  description: "Custom tabletop scene"

workspace:
  bounds: [0.1, 0.9, -0.4, 0.4]  # [xmin, xmax, ymin, ymax]
  surface_height: 0.42

props:
  - id: "red_box"
    type: "box"              # box | sphere | cylinder
    color: [1, 0, 0, 1]     # RGBA
    color_name: "red"
    size: [0.03, 0.03, 0.03] # half-extents for box, [radius] for sphere, [radius, half-height] for cylinder
    position: [0.5, 0.0, 0.45]
    rotation: [0.0, 0.0, 0.4] # euler angles [roll, pitch, yaw] in radians (optional, default [0,0,0])
    mass: 0.1
```

## Motion Control

The arm controller uses several strategies to avoid collisions with workspace objects:

- **L-shaped trajectories** — For any lateral move >3cm, the arm lifts to a safe height, moves laterally, then lowers. This prevents the arm links from sweeping through the workspace.
- **Safe transit** — The arm retracts to a safe position (near the base, high above objects) between pick and place operations.
- **Mandatory retract** — After every placement, the arm automatically retracts to the safe transit position.
- **Damped Jacobian IK** — Position is the primary objective; orientation is applied as a nullspace bias using the 7-DOF redundancy.

## Arm Configuration

The arm config (`configs/panda.yaml`) controls:

- **Model path** — MJCF file to load
- **Joint limits** — Per-joint angle ranges (radians)
- **Default positions** — Home pose
- **Gripper** — Open/close positions, force
- **IK parameters** — Tolerance, max iterations, damping, step size
- **Motion** — Interpolation steps, settling steps, position tolerance

## MuJoCo Model

`models/panda_arm.xml` defines a custom 7-DOF Panda-like arm:

- 7 revolute joints with realistic limits
- Parallel-jaw gripper (2 slide joints, 8cm max opening)
- Position-controlled actuators (PD control)
- Flat table workspace with legs
- End-effector tracking site for IK (2cm above finger tips)
- Contact physics enabled (gravity, friction, collisions)

The model uses a `<!-- PROPS_MARKER -->` comment that gets replaced dynamically with scene props at load time.

## License

MIT
