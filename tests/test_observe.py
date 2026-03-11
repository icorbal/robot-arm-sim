"""Tests for the observation poses and camera rendering."""

import numpy as np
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
    """Test observation poses."""

    def test_observe_center_succeeds(self, sim: Simulation):
        """Arm should successfully move to center observation pose."""
        result = sim.execute_commands([{"type": "observe"}])
        assert result["results"][0]["success"] is True

    def test_observe_left_succeeds(self, sim: Simulation):
        """Arm should successfully move to left observation pose."""
        result = sim.execute_commands([{"type": "observe", "pose": "left"}])
        assert result["results"][0]["success"] is True

    def test_observe_right_succeeds(self, sim: Simulation):
        """Arm should successfully move to right observation pose."""
        result = sim.execute_commands([{"type": "observe", "pose": "right"}])
        assert result["results"][0]["success"] is True

    def test_observe_eef_position(self, sim: Simulation):
        """After observe, EEF should be high above the table."""
        sim.execute_commands([{"type": "observe"}])
        state = sim.get_scene_state()
        eef_z = state["arm"]["gripper_pos"][2]
        # Should be well above the table surface (0.42)
        assert eef_z > 0.55, f"EEF Z={eef_z} too low for observation"

    def test_observe_poses_differ(self, sim: Simulation):
        """Left and right observation poses should produce different camera positions."""
        sim.execute_commands([{"type": "observe", "pose": "left"}])
        left_params = sim.get_camera_params("eye")
        left_pos = np.array(left_params["position"])

        sim.execute_commands([{"type": "observe", "pose": "right"}])
        right_params = sim.get_camera_params("eye")
        right_pos = np.array(right_params["position"])

        # Should have meaningful baseline separation
        baseline = np.linalg.norm(left_pos - right_pos)
        assert baseline > 0.05, (
            f"Baseline {baseline:.3f}m too small for useful triangulation"
        )


class TestCameraRendering:
    """Test camera rendering."""

    def test_render_eye(self, sim: Simulation):
        """Should render the end-effector camera to PNG bytes."""
        sim.execute_commands([{"type": "observe"}])
        png = sim.render_camera("eye", 320, 240)
        assert isinstance(png, bytes)
        assert len(png) > 100  # non-trivial PNG
        assert png[:8] == b'\x89PNG\r\n\x1a\n'  # PNG magic

    def test_render_different_resolutions(self, sim: Simulation):
        """Should render at different resolutions."""
        small = sim.render_camera("eye", 160, 120)
        large = sim.render_camera("eye", 640, 480)
        # Larger resolution should produce more bytes
        assert len(large) > len(small)

    def test_render_invalid_camera(self, sim: Simulation):
        """Should raise ValueError for unknown camera."""
        with pytest.raises(ValueError, match="not found"):
            sim.render_camera("nonexistent_camera")


class TestCameraParams:
    """Test camera parameter retrieval."""

    def test_get_camera_params(self, sim: Simulation):
        """Should return valid camera parameters."""
        sim.execute_commands([{"type": "observe"}])
        params = sim.get_camera_params("eye")
        assert "fovy" in params
        assert "position" in params
        assert "rotation_matrix" in params
        assert params["fovy"] == 60.0
        assert len(params["position"]) == 3
        assert len(params["rotation_matrix"]) == 3
        assert len(params["rotation_matrix"][0]) == 3

    def test_camera_params_change_with_pose(self, sim: Simulation):
        """Camera params should change when the arm moves to different poses."""
        sim.execute_commands([{"type": "observe", "pose": "left"}])
        left_params = sim.get_camera_params("eye")

        sim.execute_commands([{"type": "observe", "pose": "right"}])
        right_params = sim.get_camera_params("eye")

        # Positions should differ
        assert left_params["position"] != right_params["position"]
        # Rotation matrices should differ
        assert left_params["rotation_matrix"] != right_params["rotation_matrix"]
