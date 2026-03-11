"""FastAPI REST endpoints for the robot arm simulator."""

import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .sim import Simulation


def _get_git_version() -> dict[str, str]:
    """Read git commit hash and timestamp at startup."""
    repo_dir = Path(__file__).parent.parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        timestamp = subprocess.check_output(
            ["git", "log", "-1", "--format=%ci"],
            cwd=repo_dir, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"],
            cwd=repo_dir, stderr=subprocess.DEVNULL,
        ) != 0
        return {
            "service": "rasim",
            "commit": commit + ("-dirty" if dirty else ""),
            "committed": timestamp,
        }
    except Exception:
        return {"service": "rasim", "commit": "unknown", "committed": "unknown"}


_VERSION = _get_git_version()

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Robot Arm Simulator (RASim)",
    description="MuJoCo-based robot arm simulation with REST API",
    version="1.0.0",
)

# Global simulation instance (set by run.py)
_sim: Simulation | None = None


def set_simulation(sim: Simulation) -> None:
    """Set the global simulation instance."""
    global _sim
    _sim = sim


def get_sim() -> Simulation:
    """Get the global simulation instance."""
    if _sim is None:
        raise HTTPException(status_code=503, detail="Simulation not initialized")
    return _sim


# --- Request/Response Models ---

class Command(BaseModel):
    type: str = Field(..., description="Command type: move_to, place, grip_open, grip_close, observe")
    position: list[float] | None = Field(None, description="Target position [x, y, z] for move_to/place")
    rotation: list[float] | None = Field(None, description="Target rotation [r, p, y] for move_to")
    target_top_z: float | None = Field(None, description="Top Z of the target surface for place command")
    pose: str | None = Field(None, description="Observation pose name for observe command: center, left, right")


class ExecuteRequest(BaseModel):
    commands: list[Command] = Field(..., description="List of commands to execute sequentially")


class SceneLoadRequest(BaseModel):
    name: str = Field("custom", description="Scene name")
    description: str = Field("", description="Scene description")
    workspace: dict | None = Field(None, description="Workspace config")
    props: list[dict] = Field(..., description="List of prop definitions")


class HealthResponse(BaseModel):
    status: str = "ok"


# --- Endpoints ---

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(status="ok")


@app.get("/version")
async def version():
    """Return service version (git commit)."""
    return _VERSION


@app.get("/scene-state")
async def scene_state():
    """Get full scene state including arm position and all props."""
    sim = get_sim()
    try:
        return sim.get_scene_state()
    except Exception as e:
        logger.error(f"Error getting scene state: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/execute")
async def execute(request: ExecuteRequest):
    """Execute a list of gripper commands sequentially."""
    sim = get_sim()
    try:
        commands = [cmd.model_dump(exclude_none=True) for cmd in request.commands]
        result = sim.execute_commands(commands)
        return result
    except Exception as e:
        logger.error(f"Error executing commands: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/scene/reset")
async def scene_reset():
    """Reset the scene to initial configuration."""
    sim = get_sim()
    try:
        state = sim.reset()
        return {"status": "reset", "scene_state": state}
    except Exception as e:
        logger.error(f"Error resetting scene: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/scene/load")
async def scene_load(request: SceneLoadRequest):
    """Load a new scene configuration."""
    sim = get_sim()
    try:
        scene_data = request.model_dump()
        state = sim.load_scene(scene_data)
        return {"status": "loaded", "scene_state": state}
    except Exception as e:
        logger.error(f"Error loading scene: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# --- Camera Endpoints ---

@app.get("/eye")
async def eye(width: int = Query(640, ge=1, le=1920), height: int = Query(480, ge=1, le=1080)):
    """Render the end-effector camera and return PNG image."""
    sim = get_sim()
    try:
        png_bytes = sim.render_camera("eye", width=width, height=height)
        return Response(content=png_bytes, media_type="image/png")
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error rendering eye: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/eye/params")
async def eye_params():
    """Return camera parameters (intrinsics + extrinsics) for the end-effector camera."""
    sim = get_sim()
    try:
        params = sim.get_camera_params("eye")
        return params
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting camera params: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/interaction-zone/check")
async def check_interaction_zone():
    """Check if all props are currently within the interaction zone.

    Returns ok=true if all props are in bounds, or a list of violations.
    Used for runtime safety checks during task execution.
    """
    sim = get_sim()
    try:
        return sim.check_interaction_zone()
    except Exception as e:
        logger.error(f"Error checking interaction zone: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/interaction-zone")
async def get_interaction_zone():
    """Get the current interaction zone bounds."""
    sim = get_sim()
    iz = sim.scene_config.interaction_zone
    return {
        "interaction_zone": iz,
        "workspace_bounds": sim.scene_config.workspace_bounds,
        "surface_height": sim.scene_config.surface_height,
    }


@app.post("/interaction-zone")
async def set_interaction_zone(bounds: list[float] = None):
    """Set or clear the interaction zone.

    Body: [x_min, x_max, y_min, y_max] or null to clear.
    Note: requires scene reload to visualize the rectangle.
    """
    sim = get_sim()
    sim.scene_config.interaction_zone = bounds
    return {"interaction_zone": bounds, "note": "Call /scene/reset to see visual update"}


@app.get("/snapshot")
async def snapshot(
    width: int = Query(1024, ge=1, le=1920),
    height: int = Query(768, ge=1, le=1080),
):
    """On-demand perception snapshot.

    Captures an image and camera params at the CURRENT arm position
    (does NOT move the arm to observe pose). For mid-task situation assessment.

    Returns base64-encoded image and camera parameters.
    """
    import base64 as b64mod

    sim = get_sim()
    try:
        img = sim.render_camera("eye", width=width, height=height)
        cam_params = sim.get_camera_params("eye")

        # Also check interaction zone while we're at it
        iz_check = sim.check_interaction_zone()

        return {
            "image_b64": b64mod.b64encode(img).decode("ascii"),
            "camera": cam_params,
            "width": width,
            "height": height,
            "interaction_zone_check": iz_check,
            "scene_state": sim.get_scene_state(),
        }
    except Exception as e:
        logger.error(f"Error taking snapshot: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class ObserveMultiRequest(BaseModel):
    poses: list[str] = Field(
        default=["center", "left", "right"],
        description="List of observation pose names to visit.",
    )
    width: int = Field(640, ge=1, le=1920)
    height: int = Field(480, ge=1, le=1080)


@app.post("/observe")
async def observe_multi(request: ObserveMultiRequest):
    """Multi-view observation: visit each pose, capture image + camera params.

    Returns a list of views, each with base64-encoded PNG image and camera
    parameters (intrinsics + extrinsics at that pose).
    """
    import base64

    sim = get_sim()
    views = []
    try:
        for pose_name in request.poses:
            # Move to observation pose
            success = sim.arm.observe(pose=pose_name)
            if not success:
                views.append({
                    "pose": pose_name,
                    "success": False,
                    "error": f"Failed to reach pose '{pose_name}'",
                })
                continue

            # Settle physics
            for _ in range(sim.arm.config.settling_steps):
                sim.arm._step()

            # Capture image
            png_bytes = sim.render_camera("eye", width=request.width, height=request.height)

            # Get camera params (extrinsics change with each pose)
            cam_params = sim.get_camera_params("eye")

            views.append({
                "pose": pose_name,
                "success": True,
                "image_b64": base64.b64encode(png_bytes).decode("ascii"),
                "camera": cam_params,
            })

        return {"views": views}
    except Exception as e:
        logger.error(f"Error in observe_multi: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class ObserveTargetedRequest(BaseModel):
    target: list[float] = Field(
        ...,
        description="3D world position [x, y, z] to aim the camera at.",
        min_length=3,
        max_length=3,
    )
    width: int = Field(1024, ge=1, le=1920)
    height: int = Field(768, ge=1, le=1080)


@app.post("/observe/targeted")
async def observe_targeted(request: ObserveTargetedRequest):
    """Targeted multi-view observation: aim camera at a specific 3D point.

    Computes left/right observation poses that center the camera on the
    given target point, then captures high-resolution images from both
    viewpoints for accurate triangulation of that specific object.

    Returns two views (left, right) with images and camera parameters.
    """
    import base64

    sim = get_sim()
    try:
        # Compute poses aimed at the target
        poses = sim.arm.compute_targeted_poses(request.target)

        views = []
        for pose_name, joint_targets in poses.items():
            # Move to the computed pose using joint-space interpolation
            current_joints = np.array([
                sim.data.qpos[idx] for idx in sim.arm._joint_qpos_indices
            ])

            n_steps = sim.arm.config.interpolation_steps
            for step in range(n_steps + 1):
                alpha = step / n_steps
                alpha = 0.5 * (1 - np.cos(np.pi * alpha))
                interp = current_joints + alpha * (joint_targets - current_joints)
                for i, act_id in enumerate(sim.arm._arm_actuator_ids):
                    sim.data.ctrl[act_id] = interp[i]
                sim.arm._step()

            # Extra settling for targeted accuracy
            for _ in range(sim.arm.config.settling_steps):
                sim.arm._step()

            # Capture high-res image
            png_bytes = sim.render_camera(
                "eye", width=request.width, height=request.height
            )
            cam_params = sim.get_camera_params("eye")

            views.append({
                "pose": pose_name,
                "success": True,
                "image_b64": base64.b64encode(png_bytes).decode("ascii"),
                "camera": cam_params,
            })

            # Update current_joints for next move
            current_joints = joint_targets

        return {
            "target": request.target,
            "width": request.width,
            "height": request.height,
            "views": views,
        }
    except Exception as e:
        logger.error(f"Error in observe_targeted: {e}")
        raise HTTPException(status_code=500, detail=str(e))
