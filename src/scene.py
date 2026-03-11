"""Scene management - loads props from YAML configs and generates MJCF XML."""

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class Prop:
    """A manipulable object in the scene."""
    id: str
    type: str  # box, sphere, cylinder
    color: list[float]
    color_name: str
    size: list[float]
    position: list[float]
    mass: float = 0.1
    rotation: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])


@dataclass
class SceneConfig:
    """Scene configuration loaded from YAML."""
    name: str
    description: str
    workspace_bounds: list[float]
    surface_height: float
    props: list[Prop]
    interaction_zone: list[float] | None = None  # [x_min, x_max, y_min, y_max]


def load_scene_config(path: str | Path) -> SceneConfig:
    """Load scene configuration from a YAML file."""
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f)

    props = []
    for p in data.get("props", []):
        props.append(Prop(
            id=p["id"],
            type=p["type"],
            color=p["color"],
            color_name=p.get("color_name", "unknown"),
            size=p["size"],
            position=p["position"],
            mass=p.get("mass", 0.1),
            rotation=p.get("rotation", [0.0, 0.0, 0.0]),
        ))

    ws = data.get("workspace", {})
    iz = ws.get("interaction_zone", None)  # [x_min, x_max, y_min, y_max]
    return SceneConfig(
        name=data.get("scene", {}).get("name", "unnamed"),
        description=data.get("scene", {}).get("description", ""),
        workspace_bounds=ws.get("bounds", [0.1, 0.9, -0.4, 0.4]),
        surface_height=ws.get("surface_height", 0.42),
        props=props,
        interaction_zone=iz,
    )


def _euler_to_quat(euler: list[float]) -> list[float]:
    """Convert euler angles (roll, pitch, yaw) to quaternion (w, x, y, z)."""
    r, p, y = euler
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return [
        cr * cp * cy + sr * sp * sy,  # w
        sr * cp * cy - cr * sp * sy,  # x
        cr * sp * cy + sr * cp * sy,  # y
        cr * cp * sy - sr * sp * cy,  # z
    ]


def generate_interaction_zone_xml(bounds: list[float], surface_height: float) -> str:
    """Generate MJCF XML for the interaction zone rectangle on the table.

    Args:
        bounds: [x_min, x_max, y_min, y_max] of the interaction zone.
        surface_height: Z height of the table surface.

    Returns:
        MJCF XML snippet with 4 thin box geoms forming a visible rectangle.
    """
    x_min, x_max, y_min, y_max = bounds
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    hx = (x_max - x_min) / 2
    hy = (y_max - y_min) / 2
    z = surface_height + 0.001  # just above table
    line_w = 0.003  # line width (3mm)
    line_h = 0.001  # line height (1mm)
    rgba = "0.2 0.8 0.2 0.6"  # semi-transparent green

    lines = [
        f'    <!-- Interaction zone boundary -->',
        # Bottom edge (y_min)
        f'    <geom name="iz_edge_bottom" type="box" '
        f'pos="{cx:.4f} {y_min:.4f} {z:.4f}" '
        f'size="{hx:.4f} {line_w:.4f} {line_h:.4f}" '
        f'rgba="{rgba}" contype="0" conaffinity="0" group="2"/>',
        # Top edge (y_max)
        f'    <geom name="iz_edge_top" type="box" '
        f'pos="{cx:.4f} {y_max:.4f} {z:.4f}" '
        f'size="{hx:.4f} {line_w:.4f} {line_h:.4f}" '
        f'rgba="{rgba}" contype="0" conaffinity="0" group="2"/>',
        # Left edge (x_min)
        f'    <geom name="iz_edge_left" type="box" '
        f'pos="{x_min:.4f} {cy:.4f} {z:.4f}" '
        f'size="{line_w:.4f} {hy:.4f} {line_h:.4f}" '
        f'rgba="{rgba}" contype="0" conaffinity="0" group="2"/>',
        # Right edge (x_max)
        f'    <geom name="iz_edge_right" type="box" '
        f'pos="{x_max:.4f} {cy:.4f} {z:.4f}" '
        f'size="{line_w:.4f} {hy:.4f} {line_h:.4f}" '
        f'rgba="{rgba}" contype="0" conaffinity="0" group="2"/>',
        # Corner markers (small cubes)
        f'    <geom name="iz_corner_bl" type="box" '
        f'pos="{x_min:.4f} {y_min:.4f} {z:.4f}" '
        f'size="0.006 0.006 0.002" rgba="0.0 1.0 0.0 0.8" contype="0" conaffinity="0" group="2"/>',
        f'    <geom name="iz_corner_br" type="box" '
        f'pos="{x_max:.4f} {y_min:.4f} {z:.4f}" '
        f'size="0.006 0.006 0.002" rgba="0.0 1.0 0.0 0.8" contype="0" conaffinity="0" group="2"/>',
        f'    <geom name="iz_corner_tl" type="box" '
        f'pos="{x_min:.4f} {y_max:.4f} {z:.4f}" '
        f'size="0.006 0.006 0.002" rgba="0.0 1.0 0.0 0.8" contype="0" conaffinity="0" group="2"/>',
        f'    <geom name="iz_corner_tr" type="box" '
        f'pos="{x_max:.4f} {y_max:.4f} {z:.4f}" '
        f'size="0.006 0.006 0.002" rgba="0.0 1.0 0.0 0.8" contype="0" conaffinity="0" group="2"/>',
    ]
    return "\n".join(lines)


def validate_props_in_bounds(props: list['Prop'], bounds: list[float]) -> list[dict]:
    """Check if all props are within the interaction zone.

    Returns list of violations (empty = all good).
    """
    x_min, x_max, y_min, y_max = bounds
    violations = []
    for prop in props:
        px, py = prop.position[0], prop.position[1]
        if not (x_min <= px <= x_max and y_min <= py <= y_max):
            violations.append({
                "id": prop.id,
                "position": [px, py],
                "bounds": bounds,
                "reason": f"Object at ({px:.4f}, {py:.4f}) is outside interaction zone "
                          f"[{x_min:.4f}..{x_max:.4f}, {y_min:.4f}..{y_max:.4f}]",
            })
    return violations


def generate_props_xml(props: list[Prop]) -> str:
    """Generate MJCF XML snippet for scene props."""
    lines = []
    for prop in props:
        color_str = " ".join(f"{c:.2f}" for c in prop.color)
        pos_str = " ".join(f"{p:.4f}" for p in prop.position)

        # Rotation: convert euler (roll, pitch, yaw) to MuJoCo quaternion
        has_rotation = any(abs(a) > 1e-6 for a in prop.rotation)
        quat_attr = ""
        if has_rotation:
            quat = _euler_to_quat(prop.rotation)
            quat_str = " ".join(f"{q:.6f}" for q in quat)
            quat_attr = f' quat="{quat_str}"'

        if prop.type == "box":
            size_str = " ".join(f"{s:.4f}" for s in prop.size)
            geom_type = "box"
        elif prop.type == "sphere":
            size_str = f"{prop.size[0]:.4f}"
            geom_type = "sphere"
        elif prop.type == "cylinder":
            size_str = " ".join(f"{s:.4f}" for s in prop.size[:2])
            geom_type = "cylinder"
        else:
            logger.warning(f"Unknown prop type: {prop.type}, skipping {prop.id}")
            continue

        lines.append(
            f'    <body name="{prop.id}" pos="{pos_str}"{quat_attr}>'
            f'\n      <freejoint name="{prop.id}_joint"/>'
            f'\n      <geom name="{prop.id}_geom" type="{geom_type}" '
            f'size="{size_str}" rgba="{color_str}" mass="{prop.mass:.3f}" '
            f'condim="4" friction="1.0 0.005 0.0001"/>'
            f'\n    </body>'
        )

    return "\n".join(lines)


def build_model_xml(
    base_xml_path: str | Path,
    props: list[Prop],
    interaction_zone: list[float] | None = None,
    surface_height: float = 0.42,
) -> str:
    """Build complete MJCF XML by inserting props and interaction zone into the base model.

    Args:
        base_xml_path: Path to the base MJCF XML template.
        props: List of scene props to inject.
        interaction_zone: Optional [x_min, x_max, y_min, y_max] bounds to visualize.
        surface_height: Table surface Z height.
    """
    base_xml_path = Path(base_xml_path)
    with open(base_xml_path) as f:
        xml_content = f.read()

    props_xml = generate_props_xml(props)

    iz_xml = ""
    if interaction_zone:
        iz_xml = "\n" + generate_interaction_zone_xml(interaction_zone, surface_height)

    # Replace the marker with actual props + interaction zone
    xml_content = xml_content.replace(
        "<!-- PROPS_MARKER -->",
        f"<!-- Dynamic props -->\n{props_xml}{iz_xml}"
    )

    return xml_content


def get_prop_state(model: Any, data: Any, prop: Prop) -> dict:
    """Get current state of a prop from MuJoCo data."""
    import mujoco

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prop.id)
    if body_id < 0:
        return {
            "id": prop.id,
            "type": prop.type,
            "color": prop.color_name,
            "pos": prop.position,
            "rot": [0.0, 0.0, 0.0],
            "size": prop.size,
        }

    pos = data.xpos[body_id].copy().tolist()

    # Get rotation as euler angles from quaternion
    quat = data.xquat[body_id].copy()
    rot = _quat_to_euler(quat).tolist()

    return {
        "id": prop.id,
        "type": prop.type,
        "color": prop.color_name,
        "pos": [round(p, 4) for p in pos],
        "rot": [round(r, 4) for r in rot],
        "size": prop.size,
    }


def _quat_to_euler(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to euler angles (roll, pitch, yaw)."""
    w, x, y, z = quat
    # Roll
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    # Pitch
    sinp = 2 * (w * y - z * x)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)
    # Yaw
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw])
