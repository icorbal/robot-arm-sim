"""Tests for the observation pose and camera rendering."""

import pytest

from src.sim import Simulation


@pytest.fixture(scope="module")
def sim():
    """Create a single simulation instance for all tests in this module.

    Module-scoped to avoid MuJoCo OpenGL context conflicts from multiple
    Renderer instances across different Simulation objects.
    """
    return Simulation(
        arm_config_path="configs/panda.yaml",
        scene_config_path="configs/scenes/blocks.yaml",
        visualize=False,
    )


class TestObserve:
    """Test observation pose."""

    def test_observe_succeeds(self, sim: Simulation):
        """Arm should successfully move to observation pose."""
        result = sim.execute_commands([{"type": "observe"}])
        assert result["results"][0]["success"] is True

    def test_observe_eef_position(self, sim: Simulation):
        """After observe, EEF should be high above the table."""
        sim.execute_commands([{"type": "observe"}])
        state = sim.get_scene_state()
        eef_z = state["arm"]["gripper_pos"][2]
        # Should be well above the table surface (0.42)
        assert eef_z > 0.55, f"EEF Z={eef_z} too low for observation"


class TestCameraRendering:
    """Test camera rendering."""

    def test_render_left_eye(self, sim: Simulation):
        """Should render left eye camera to PNG bytes."""
        sim.execute_commands([{"type": "observe"}])
        png = sim.render_camera("eye_left", 320, 240)
        assert isinstance(png, bytes)
        assert len(png) > 100  # non-trivial PNG
        assert png[:8] == b'\x89PNG\r\n\x1a\n'  # PNG magic

    def test_render_right_eye(self, sim: Simulation):
        """Should render right eye camera to PNG bytes."""
        png = sim.render_camera("eye_right", 320, 240)
        assert isinstance(png, bytes)
        assert png[:8] == b'\x89PNG\r\n\x1a\n'

    def test_render_invalid_camera(self, sim: Simulation):
        """Should raise ValueError for unknown camera."""
        with pytest.raises(ValueError, match="not found"):
            sim.render_camera("nonexistent_camera")


class TestCameraParams:
    """Test camera parameter retrieval."""

    def test_get_camera_params(self, sim: Simulation):
        """Should return valid camera parameters."""
        params = sim.get_camera_params("eye_left")
        assert "fovy" in params
        assert "position" in params
        assert "rotation_matrix" in params
        assert params["fovy"] == 60.0
        assert len(params["position"]) == 3
        assert len(params["rotation_matrix"]) == 3
        assert len(params["rotation_matrix"][0]) == 3

    def test_stereo_baseline(self, sim: Simulation):
        """Left and right cameras should have different Y positions (~4cm apart)."""
        left = sim.get_camera_params("eye_left")
        right = sim.get_camera_params("eye_right")
        # Y-axis separation
        dy = abs(left["position"][1] - right["position"][1])
        assert 0.02 < dy < 0.10, f"Stereo baseline {dy}m outside expected range"
