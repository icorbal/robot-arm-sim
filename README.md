# Robot Arm Simulator (RASim)

MuJoCo-based 7-DOF robot arm simulator with a REST API. Simulates a Franka Panda-like arm with a parallel-jaw gripper on a tabletop workspace.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Start with defaults (port 8100, blocks scene)
python run.py

# Custom configuration
python run.py --port 8100 --scene configs/scenes/blocks.yaml --arm configs/panda.yaml

# With visualization (requires display)
python run.py --visualize

# Debug logging
python run.py --log-level DEBUG
```

## API

### `GET /health`
Health check.
```json
{"status": "ok"}
```

### `GET /scene-state`
Returns full scene state:
```json
{
  "arm": {
    "gripper_pos": [0.5, 0.0, 0.8],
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

### `POST /execute`
Execute gripper commands sequentially:
```json
{
  "commands": [
    {"type": "move_to", "position": [0.5, 0.0, 0.6]},
    {"type": "grip_close"},
    {"type": "move_to", "position": [0.5, 0.0, 0.8]},
    {"type": "grip_open"}
  ]
}
```

Returns execution results + final scene state.

### `POST /scene/reset`
Reset scene to initial configuration.

### `POST /scene/load`
Load a new scene:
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
      "mass": 0.1
    }
  ]
}
```

## Architecture

- **sim.py** — MuJoCo simulation engine lifecycle
- **arm.py** — Arm controller with Jacobian-based IK and smooth motion interpolation
- **scene.py** — Scene/prop management with dynamic MJCF XML generation
- **api.py** — FastAPI REST endpoints

## Scene Configuration

Scene YAML files define manipulable objects:

```yaml
scene:
  name: "my_scene"
props:
  - id: "red_box"
    type: "box"          # box, sphere, cylinder
    color: [1, 0, 0, 1]  # RGBA
    color_name: "red"
    size: [0.03, 0.03, 0.03]
    position: [0.5, 0.0, 0.45]
    mass: 0.1
```

## MuJoCo Model

The arm model (`models/panda_arm.xml`) is a custom MJCF defining a 7-DOF Panda-like arm with:
- Position-controlled actuators for each joint
- Parallel-jaw gripper with slide joints
- Mounted on a flat table workspace
- Realistic joint limits and dynamics
