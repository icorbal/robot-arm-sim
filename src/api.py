"""FastAPI REST endpoints for the robot arm simulator."""

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .sim import Simulation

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
