"""MuJoCo simulation engine - manages the physics simulation lifecycle."""

import io
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

# Auto-detect headless environment and set EGL backend for offscreen rendering
if "DISPLAY" not in os.environ and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import mujoco.viewer
import numpy as np

from .arm import ArmConfig, ArmController, load_arm_config
from .scene import (
    Prop,
    SceneConfig,
    build_model_xml,
    get_prop_state,
    load_scene_config,
    validate_props_in_bounds,
)

logger = logging.getLogger(__name__)

# Target viewer refresh rate (Hz) when visualizing
_VIEWER_FPS = 60
# How many sim steps between viewer syncs (computed at init from timestep)


class Simulation:
    """MuJoCo simulation engine wrapping model, data, arm controller, and scene."""

    def __init__(self, arm_config_path: str, scene_config_path: str, visualize: bool = False):
        self._arm_config_path = arm_config_path
        self._scene_config_path = scene_config_path
        self._visualize = visualize
        self._viewer = None
        self._viewer_lock = threading.Lock()
        self._last_sync_time: float = 0.0
        self._step_count: int = 0
        self._steps_per_sync: int = 1  # updated after model loads

        self.arm_config: ArmConfig = load_arm_config(arm_config_path)
        self.scene_config: SceneConfig = load_scene_config(scene_config_path)

        self._init_simulation()

    def _init_simulation(self) -> None:
        """Initialize MuJoCo model and data from configs."""
        # Resolve model path relative to arm config
        arm_config_dir = Path(self._arm_config_path).parent.parent
        model_path = arm_config_dir / self.arm_config.model_path

        logger.info(f"Building model from {model_path} with {len(self.scene_config.props)} props")

        # Build XML with props and interaction zone injected
        xml_string = build_model_xml(
            model_path,
            self.scene_config.props,
            interaction_zone=self.scene_config.interaction_zone,
            surface_height=self.scene_config.surface_height,
        )

        # Load into MuJoCo
        self.model = mujoco.MjModel.from_xml_string(xml_string)
        self.data = mujoco.MjData(self.model)

        # Initialize arm controller (with real-time callback when visualizing)
        self.arm = ArmController(
            self.model, self.data, self.arm_config,
            step_callback=self._realtime_step_callback if self._visualize else None,
        )

        # Compute how many sim steps per viewer sync frame
        sim_rate = 1.0 / self.model.opt.timestep  # e.g. 500 Hz
        self._steps_per_sync = max(1, int(sim_rate / _VIEWER_FPS))  # e.g. 8

        # Set arm to home position
        self.arm.set_to_home()

        # Forward to initialize all derived quantities
        mujoco.mj_forward(self.model, self.data)

        # Launch viewer if requested
        if self._visualize:
            self._open_viewer()

        logger.info("Simulation initialized successfully")

    # -- Viewer management --------------------------------------------------

    def _open_viewer(self) -> None:
        """Open MuJoCo passive viewer (non-blocking, runs in background thread)."""
        self._close_viewer()
        try:
            self._viewer = mujoco.viewer.launch_passive(
                self.model, self.data, show_left_ui=False, show_right_ui=False
            )
            logger.info("MuJoCo viewer opened")
        except Exception as e:
            logger.warning(f"Could not open viewer: {e}")
            self._viewer = None

    def _close_viewer(self) -> None:
        """Close the viewer if it's open."""
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None

    def _sync_viewer(self) -> None:
        """Sync viewer with current simulation state."""
        if self._viewer is not None:
            try:
                self._viewer.sync()
            except Exception:
                # Viewer was closed by the user
                self._viewer = None

    def _realtime_step_callback(self) -> None:
        """Called after each mj_step during arm motion.

        Batches steps and sleeps once per viewer frame (~60fps) instead of
        every single step.  This avoids thousands of tiny time.sleep() calls
        whose OS overhead dominates and spike CPU usage.
        """
        self._step_count += 1

        if self._step_count < self._steps_per_sync:
            return  # accumulate steps, no sleep yet

        # Time for a viewer frame — sync and pace
        self._step_count = 0
        frame_duration = self._steps_per_sync * self.model.opt.timestep  # ~0.016s

        # Sync viewer
        if self._viewer is not None:
            try:
                self._viewer.sync()
            except Exception:
                self._viewer = None

        # Real-time pacing: measure elapsed and sleep the remainder
        now = time.monotonic()
        elapsed = now - self._last_sync_time if self._last_sync_time > 0 else frame_duration
        sleep_time = frame_duration - elapsed
        if sleep_time > 0.001:
            time.sleep(sleep_time)
        self._last_sync_time = time.monotonic()

    def reset(self) -> dict:
        """Reset simulation to initial state."""
        logger.info("Resetting simulation")
        self.scene_config = load_scene_config(self._scene_config_path)
        self._init_simulation()
        self._sync_viewer()
        return self.get_scene_state()

    def load_scene(self, scene_data: dict) -> dict:
        """Load a new scene from config data (not file).

        If an interaction_zone is defined, validates that all props are within bounds.
        Raises ValueError if any prop is outside the interaction zone.
        """
        logger.info("Loading new scene")
        props = []
        for p in scene_data.get("props", []):
            props.append(Prop(
                id=p["id"],
                type=p["type"],
                color=p["color"],
                color_name=p.get("color_name", "unknown"),
                size=p["size"],
                position=p["position"],
                mass=p.get("mass", 0.1),
            ))

        ws = scene_data.get("workspace", {})
        iz = ws.get("interaction_zone", self.scene_config.interaction_zone)

        # Validate props against interaction zone
        if iz:
            violations = validate_props_in_bounds(props, iz)
            if violations:
                msgs = [v["reason"] for v in violations]
                raise ValueError(
                    f"Props outside interaction zone: {'; '.join(msgs)}"
                )

        self.scene_config = SceneConfig(
            name=scene_data.get("name", "custom"),
            description=scene_data.get("description", ""),
            workspace_bounds=ws.get("bounds", self.scene_config.workspace_bounds),
            surface_height=ws.get("surface_height", self.scene_config.surface_height),
            props=props,
            interaction_zone=iz,
        )
        self._init_simulation()
        self._sync_viewer()
        return self.get_scene_state()

    def execute_commands(self, commands: list[dict]) -> dict:
        """Execute a list of gripper commands sequentially.

        Commands format:
        [
            {"type": "move_to", "position": [x, y, z], "rotation": [r, p, y]},
            {"type": "grip_open"},
            {"type": "grip_close"},
        ]
        """
        results = []
        for i, cmd in enumerate(commands):
            cmd_type = cmd.get("type", "")
            logger.info(f"Executing command {i+1}/{len(commands)}: {cmd_type}")

            if cmd_type == "move_to":
                pos = cmd.get("position")
                rot = cmd.get("rotation")
                if pos is None:
                    results.append({"command": cmd_type, "success": False, "error": "Missing position"})
                    continue
                success = self.arm.move_to(pos, rot)
                self._sync_viewer()
                results.append({"command": cmd_type, "success": success, "position": pos})

            elif cmd_type == "place":
                pos = cmd.get("position")
                target_top_z = cmd.get("target_top_z")
                if pos is None or target_top_z is None:
                    results.append({"command": cmd_type, "success": False,
                                    "error": "Missing position or target_top_z"})
                    continue
                success = self.arm.place_at(pos, target_top_z)
                self._sync_viewer()
                results.append({"command": cmd_type, "success": success, "position": pos})

            elif cmd_type == "retract":
                success = self.arm.retract_to_safe()
                self._sync_viewer()
                results.append({"command": cmd_type, "success": success})

            elif cmd_type == "grip_open":
                success = self.arm.grip_open()
                self._sync_viewer()
                results.append({"command": cmd_type, "success": success})

            elif cmd_type == "grip_close":
                success = self.arm.grip_close()
                self._sync_viewer()
                results.append({"command": cmd_type, "success": success})

            elif cmd_type == "observe":
                pose = cmd.get("pose", "center")
                success = self.arm.observe(pose=pose)
                self._sync_viewer()
                results.append({"command": cmd_type, "pose": pose, "success": success})

            else:
                results.append({"command": cmd_type, "success": False, "error": f"Unknown command: {cmd_type}"})

        return {
            "commands_executed": len(commands),
            "results": results,
            "scene_state": self.get_scene_state(),
        }

    def get_scene_state(self) -> dict:
        """Get full scene state including arm and all props."""
        arm_state = self.arm.get_state()

        props_state = []
        for prop in self.scene_config.props:
            props_state.append(get_prop_state(self.model, self.data, prop))

        result = {
            "arm": arm_state,
            "props": props_state,
            "workspace": {
                "bounds": self.scene_config.workspace_bounds,
                "surface_height": self.scene_config.surface_height,
            },
        }
        if self.scene_config.interaction_zone:
            result["workspace"]["interaction_zone"] = self.scene_config.interaction_zone
        return result

    def _get_renderer(self, width: int, height: int) -> mujoco.Renderer:
        """Get or create a cached renderer for the given resolution."""
        key = (width, height)
        if not hasattr(self, "_renderers"):
            self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height, width)
        return self._renderers[key]

    def render_camera(self, camera_name: str, width: int = 640, height: int = 480) -> bytes:
        """Render a camera view and return PNG bytes.

        Args:
            camera_name: Name of the camera in the MuJoCo model (e.g. "eye_left").
            width: Image width in pixels.
            height: Image height in pixels.

        Returns:
            PNG-encoded image bytes.
        """
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found in model")

        renderer = self._get_renderer(width, height)
        renderer.update_scene(self.data, camera=cam_id)
        pixels = renderer.render()  # numpy uint8 array (H, W, 3)

        # Encode as PNG
        from PIL import Image
        img = Image.fromarray(pixels)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def get_camera_params(self, camera_name: str) -> dict:
        """Get camera intrinsics and extrinsics for a named camera.

        Args:
            camera_name: Name of the camera in the MuJoCo model.

        Returns:
            Dict with fovy, resolution, position (world), rotation_matrix (world).
        """
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found in model")

        fovy = float(self.model.cam_fovy[cam_id])
        pos = self.data.cam_xpos[cam_id].tolist()
        rot_mat = self.data.cam_xmat[cam_id].reshape(3, 3).tolist()

        return {
            "name": camera_name,
            "fovy": fovy,
            "position": pos,
            "rotation_matrix": rot_mat,
        }

    def check_interaction_zone(self) -> dict:
        """Check if all props are within the interaction zone.

        Returns:
            Dict with 'ok' bool and 'violations' list.
        """
        iz = self.scene_config.interaction_zone
        if not iz:
            return {"ok": True, "violations": [], "interaction_zone": None}

        x_min, x_max, y_min, y_max = iz
        violations = []
        for prop in self.scene_config.props:
            state = get_prop_state(self.model, self.data, prop)
            px, py = state["pos"][0], state["pos"][1]
            if not (x_min <= px <= x_max and y_min <= py <= y_max):
                violations.append({
                    "id": prop.id,
                    "position": state["pos"],
                    "reason": f"Object '{prop.id}' at ({px:.4f}, {py:.4f}) is outside "
                              f"interaction zone [{x_min:.4f}..{x_max:.4f}, {y_min:.4f}..{y_max:.4f}]",
                })

        return {
            "ok": len(violations) == 0,
            "violations": violations,
            "interaction_zone": iz,
        }

    def step(self, n: int = 1) -> None:
        """Step the simulation forward."""
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
        self._sync_viewer()
