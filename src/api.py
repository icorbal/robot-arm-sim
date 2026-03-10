"""FastAPI REST endpoints for the robot arm simulator."""

import logging
import subprocess
from pathlib import Path
from typing import Any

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
    type: str = Field(..., description="Command type: move_to, place, grip_open, grip_close")
    position: list[float] | None = Field(None, description="Target position [x, y, z] for move_to/place")
    rotation: list[float] | None = Field(None, description="Target rotation [r, p, y] for move_to")
    target_top_z: float | None = Field(None, description="Top Z of the target surface for place command")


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


# --- Stereo Camera Endpoints ---

@app.get("/eye/left")
async def eye_left(width: int = Query(640, ge=1, le=1920), height: int = Query(480, ge=1, le=1080)):
    """Render left eye camera and return PNG image."""
    sim = get_sim()
    try:
        png_bytes = sim.render_camera("eye_left", width=width, height=height)
        return Response(content=png_bytes, media_type="image/png")
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error rendering left eye: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/eye/right")
async def eye_right(width: int = Query(640, ge=1, le=1920), height: int = Query(480, ge=1, le=1080)):
    """Render right eye camera and return PNG image."""
    sim = get_sim()
    try:
        png_bytes = sim.render_camera("eye_right", width=width, height=height)
        return Response(content=png_bytes, media_type="image/png")
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error rendering right eye: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/eye/params")
async def eye_params():
    """Return camera intrinsics and extrinsics for both stereo cameras."""
    sim = get_sim()
    try:
        left = sim.get_camera_params("eye_left")
        right = sim.get_camera_params("eye_right")
        return {"left": left, "right": right}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting camera params: {e}")
        raise HTTPException(status_code=500, detail=str(e))
