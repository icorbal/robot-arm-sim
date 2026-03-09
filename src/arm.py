"""Arm abstraction - IK solver and motion control for the Panda arm."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass
class ArmConfig:
    """Configuration for the robot arm."""
    model_path: str
    joint_names: list[str]
    joint_limits: dict[str, list[float]]
    default_positions: dict[str, float]
    gripper_joints: list[str]
    gripper_open_pos: float
    gripper_close_pos: float
    gripper_force: float
    eef_site_name: str
    eef_body_name: str
    arm_actuators: list[str]
    gripper_actuators: list[str]
    ik_tolerance: float
    ik_max_iterations: int
    ik_step_size: float
    ik_damping: float
    interpolation_steps: int
    settling_steps: int
    position_tolerance: float


def load_arm_config(path: str | Path) -> ArmConfig:
    """Load arm configuration from YAML."""
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f)

    return ArmConfig(
        model_path=data["model"]["path"],
        joint_names=data["joints"]["names"],
        joint_limits=data["joints"]["limits"],
        default_positions=data["joints"]["default_positions"],
        gripper_joints=data["gripper"]["joints"],
        gripper_open_pos=data["gripper"]["open_position"],
        gripper_close_pos=data["gripper"]["close_position"],
        gripper_force=data["gripper"]["force"],
        eef_site_name=data["eef"]["site_name"],
        eef_body_name=data["eef"]["body_name"],
        arm_actuators=data["actuators"]["arm"],
        gripper_actuators=data["actuators"]["gripper"],
        ik_tolerance=data["ik"]["tolerance"],
        ik_max_iterations=data["ik"]["max_iterations"],
        ik_step_size=data["ik"]["step_size"],
        ik_damping=data["ik"]["damping"],
        interpolation_steps=data["motion"]["interpolation_steps"],
        settling_steps=data["motion"]["settling_steps"],
        position_tolerance=data["motion"]["position_tolerance"],
    )


class ArmController:
    """Controls the robot arm - IK, motion planning, gripper."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, config: ArmConfig,
                 step_callback: Any = None):
        self.model = model
        self.data = data
        self.config = config
        self._gripper_open = True
        self._step_callback = step_callback

        # Cache joint and actuator IDs
        self._joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in config.joint_names
        ]
        self._joint_qpos_indices = [model.jnt_qposadr[jid] for jid in self._joint_ids]
        self._joint_dof_indices = [model.jnt_dofadr[jid] for jid in self._joint_ids]

        self._arm_actuator_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in config.arm_actuators
        ]
        self._gripper_actuator_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in config.gripper_actuators
        ]

        self._eef_site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, config.eef_site_name
        )
        self._eef_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, config.eef_body_name
        )

        logger.info(f"ArmController initialized with {len(self._joint_ids)} joints")

    def _step(self) -> None:
        """Single simulation step with optional viewer sync callback."""
        mujoco.mj_step(self.model, self.data)
        if self._step_callback is not None:
            self._step_callback()

    def get_eef_position(self) -> np.ndarray:
        """Get current end-effector position."""
        return self.data.site_xpos[self._eef_site_id].copy()

    def get_eef_rotation(self) -> np.ndarray:
        """Get current end-effector rotation as euler angles."""
        xmat = self.data.site_xmat[self._eef_site_id].reshape(3, 3)
        return _rotation_matrix_to_euler(xmat)

    def get_joint_positions(self) -> list[float]:
        """Get current joint positions."""
        return [float(self.data.qpos[idx]) for idx in self._joint_qpos_indices]

    def is_gripper_open(self) -> bool:
        """Check if gripper is open."""
        return self._gripper_open

    def set_to_home(self) -> None:
        """Move arm to home/default position."""
        for i, name in enumerate(self.config.joint_names):
            idx = self._joint_qpos_indices[i]
            self.data.qpos[idx] = self.config.default_positions[name]
            self.data.ctrl[self._arm_actuator_ids[i]] = self.config.default_positions[name]

        # Open gripper
        for act_id in self._gripper_actuator_ids:
            self.data.ctrl[act_id] = self.config.gripper_open_pos
        self._gripper_open = True

        mujoco.mj_forward(self.model, self.data)
        logger.info("Arm set to home position")

    def solve_ik(self, target_pos: np.ndarray, target_rot: np.ndarray | None = None) -> np.ndarray | None:
        """Solve inverse kinematics using damped least squares (Jacobian-based).

        Args:
            target_pos: Target position [x, y, z]
            target_rot: Target rotation as euler angles [r, p, y] (optional)

        Returns:
            Joint positions if solution found, None otherwise
        """
        cfg = self.config
        n_joints = len(self._joint_ids)

        # Save current state
        qpos_save = self.data.qpos.copy()
        qvel_save = self.data.qvel.copy()
        ctrl_save = self.data.ctrl.copy()

        # Start from current joint positions
        q = np.array([self.data.qpos[idx] for idx in self._joint_qpos_indices])

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        for iteration in range(cfg.ik_max_iterations):
            # Set joint positions and forward kinematics
            for i, idx in enumerate(self._joint_qpos_indices):
                self.data.qpos[idx] = q[i]
            mujoco.mj_forward(self.model, self.data)

            # Current EEF position
            current_pos = self.data.site_xpos[self._eef_site_id].copy()
            pos_error = target_pos - current_pos

            error_norm = np.linalg.norm(pos_error)
            if error_norm < cfg.ik_tolerance:
                logger.debug(f"IK converged in {iteration} iterations (error: {error_norm:.6f})")
                # Restore state but return solution
                self.data.qpos[:] = qpos_save
                self.data.qvel[:] = qvel_save
                self.data.ctrl[:] = ctrl_save
                mujoco.mj_forward(self.model, self.data)
                return q.copy()

            # Compute Jacobian
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self._eef_site_id)

            # Extract columns for our joints
            J = np.zeros((3, n_joints))
            for i, dof_idx in enumerate(self._joint_dof_indices):
                J[:, i] = jacp[:, dof_idx]

            # Damped least squares: dq = J^T (J J^T + λ²I)^{-1} error
            lam = cfg.ik_damping
            JJT = J @ J.T + (lam ** 2) * np.eye(3)
            dq = J.T @ np.linalg.solve(JJT, pos_error)

            # Scale step
            dq_norm = np.linalg.norm(dq)
            if dq_norm > cfg.ik_step_size:
                dq = dq * (cfg.ik_step_size / dq_norm)

            q += dq

            # Clamp to joint limits
            for i, name in enumerate(cfg.joint_names):
                lo, hi = cfg.joint_limits[name]
                q[i] = np.clip(q[i], lo, hi)

        # Restore state
        self.data.qpos[:] = qpos_save
        self.data.qvel[:] = qvel_save
        self.data.ctrl[:] = ctrl_save
        mujoco.mj_forward(self.model, self.data)

        logger.warning(f"IK did not converge after {cfg.ik_max_iterations} iterations (error: {error_norm:.6f})")
        # Return best solution anyway if close enough
        if error_norm < cfg.ik_tolerance * 5:
            return q.copy()
        return None

    def move_to(self, target_pos: list[float], target_rot: list[float] | None = None) -> bool:
        """Move end-effector to target position.

        Args:
            target_pos: Target [x, y, z]
            target_rot: Target rotation [r, p, y] (optional, currently position-only IK)

        Returns:
            True if motion completed successfully
        """
        target = np.array(target_pos)
        logger.info(f"Moving to position: {target_pos}")

        # Solve IK
        joint_targets = self.solve_ik(target)
        if joint_targets is None:
            logger.error(f"IK failed for target position: {target_pos}")
            return False

        # Get current joint positions
        current_joints = np.array([self.data.qpos[idx] for idx in self._joint_qpos_indices])

        # Interpolate motion
        n_steps = self.config.interpolation_steps
        for step in range(n_steps + 1):
            alpha = step / n_steps
            # Smooth interpolation (ease in-out)
            alpha = 0.5 * (1 - np.cos(np.pi * alpha))
            interp_joints = current_joints + alpha * (joint_targets - current_joints)

            # Set actuator targets
            for i, act_id in enumerate(self._arm_actuator_ids):
                self.data.ctrl[act_id] = interp_joints[i]

            # Step simulation
            self._step()

        # Settle
        for _ in range(self.config.settling_steps):
            self._step()

        # Check final position
        final_pos = self.get_eef_position()
        error = np.linalg.norm(final_pos - target)
        success = bool(error < self.config.position_tolerance)
        if success:
            logger.info(f"Move completed. Final error: {error:.4f}")
        else:
            logger.warning(f"Move completed with high error: {error:.4f}")
        return success

    def grip_open(self) -> bool:
        """Open the gripper."""
        logger.info("Opening gripper")
        for act_id in self._gripper_actuator_ids:
            self.data.ctrl[act_id] = self.config.gripper_open_pos

        # Let simulation settle
        for _ in range(self.config.settling_steps):
            self._step()

        self._gripper_open = True
        return True

    def grip_close(self) -> bool:
        """Close the gripper."""
        logger.info("Closing gripper")
        for act_id in self._gripper_actuator_ids:
            self.data.ctrl[act_id] = self.config.gripper_close_pos

        # Let simulation settle
        for _ in range(self.config.settling_steps):
            self._step()

        self._gripper_open = False
        return True

    def get_state(self) -> dict:
        """Get current arm state."""
        pos = self.get_eef_position()
        rot = self.get_eef_rotation()
        return {
            "gripper_pos": [round(float(p), 4) for p in pos],
            "gripper_rot": [round(float(r), 4) for r in rot],
            "grip_open": self._gripper_open,
            "joint_positions": [round(float(j), 4) for j in self.get_joint_positions()],
        }


def _rotation_matrix_to_euler(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to euler angles (roll, pitch, yaw)."""
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0

    return np.array([roll, pitch, yaw])
