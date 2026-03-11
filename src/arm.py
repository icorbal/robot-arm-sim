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

    def _apply_gravity_compensation(self) -> None:
        """Add feedforward gravity+Coriolis torques so position actuators
        only need to handle tracking error, not fight gravity.

        Uses MuJoCo's ``qfrc_bias`` (gravity + Coriolis) and applies it
        directly via ``qfrc_applied`` for each arm joint DOF.
        """
        for dof_idx in self._joint_dof_indices:
            self.data.qfrc_applied[dof_idx] = self.data.qfrc_bias[dof_idx]

    def _step(self) -> None:
        """Single simulation step with gravity compensation and optional viewer sync."""
        self._apply_gravity_compensation()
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

        Position is the primary objective. Orientation is applied as a
        nullspace bias using the arm's redundant DOF (7 joints > 3 position DOF),
        so it never fights with position accuracy.

        Args:
            target_pos: Target position [x, y, z]
            target_rot: Target rotation as euler angles [r, p, y] (optional).
                        If None, defaults to top-down orientation (-Z).

        Returns:
            Joint positions if solution found, None otherwise
        """
        cfg = self.config
        n_joints = len(self._joint_ids)

        # Default to top-down grasp: gripper Z-axis points down
        if target_rot is not None:
            target_rot_mat = _euler_to_rotation_matrix(np.array(target_rot))
        else:
            target_rot_mat = np.array([
                [1.0,  0.0,  0.0],
                [0.0, -1.0,  0.0],
                [0.0,  0.0, -1.0],
            ])

        # Save current state
        qpos_save = self.data.qpos.copy()
        qvel_save = self.data.qvel.copy()
        ctrl_save = self.data.ctrl.copy()

        # Start from current joint positions
        q = np.array([self.data.qpos[idx] for idx in self._joint_qpos_indices])

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        best_q = q.copy()
        best_pos_error = float("inf")

        for iteration in range(cfg.ik_max_iterations):
            # Set joint positions and forward kinematics
            for i, idx in enumerate(self._joint_qpos_indices):
                self.data.qpos[idx] = q[i]
            mujoco.mj_forward(self.model, self.data)

            # Position error
            current_pos = self.data.site_xpos[self._eef_site_id].copy()
            pos_error = target_pos - current_pos
            pos_error_norm = np.linalg.norm(pos_error)

            if pos_error_norm < best_pos_error:
                best_pos_error = pos_error_norm
                best_q = q.copy()

            if pos_error_norm < cfg.ik_tolerance:
                logger.debug(f"IK converged in {iteration} iters (pos: {pos_error_norm:.6f})")
                self.data.qpos[:] = qpos_save
                self.data.qvel[:] = qvel_save
                self.data.ctrl[:] = ctrl_save
                mujoco.mj_forward(self.model, self.data)
                return q.copy()

            # Compute Jacobians
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self._eef_site_id)

            # Extract position Jacobian columns for our joints
            Jp = np.zeros((3, n_joints))
            Jr = np.zeros((3, n_joints))
            for i, dof_idx in enumerate(self._joint_dof_indices):
                Jp[:, i] = jacp[:, dof_idx]
                Jr[:, i] = jacr[:, dof_idx]

            # Primary: position via damped least squares
            lam = cfg.ik_damping
            JJT = Jp @ Jp.T + (lam ** 2) * np.eye(3)
            dq_pos = Jp.T @ np.linalg.solve(JJT, pos_error)

            # Nullspace orientation bias: project orientation correction into
            # the nullspace of the position Jacobian so it doesn't hurt position
            # N = I - J^+ J (nullspace projector)
            J_pinv = Jp.T @ np.linalg.solve(JJT, Jp)  # J^+ J
            N = np.eye(n_joints) - J_pinv

            # Orientation error
            current_rot_mat = self.data.site_xmat[self._eef_site_id].reshape(3, 3)
            rot_error_mat = target_rot_mat @ current_rot_mat.T
            rot_error = _rotation_matrix_to_rotvec(rot_error_mat)

            # Orientation correction projected through nullspace
            dq_orient = 0.5 * N @ (Jr.T @ rot_error)

            dq = dq_pos + dq_orient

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

        logger.warning(
            f"IK did not converge after {cfg.ik_max_iterations} iters "
            f"(pos: {best_pos_error:.4f})"
        )
        if best_pos_error < cfg.ik_tolerance * 5:
            return best_q.copy()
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

        current_pos = self.get_eef_position()

        # For moves with ANY lateral (XY) component, use an L-shaped
        # trajectory: lift up → move laterally → lower to target.  This keeps
        # the arm's swept volume predictable and prevents collisions with props.
        # Joint-space interpolation is ONLY used for near-vertical moves
        # (e.g., lowering onto an object from directly above).
        lateral_dist = float(np.linalg.norm(target[:2] - current_pos[:2]))

        if lateral_dist > 0.03:
            return self._move_l_shaped(current_pos, target)
        else:
            return self._move_joint_space(target)

    def _move_joint_space(self, target: np.ndarray) -> bool:
        """Move using joint-space interpolation (good for short/vertical moves)."""
        joint_targets = self.solve_ik(target)
        if joint_targets is None:
            logger.error(f"IK failed for target position: {target}")
            return False

        current_joints = np.array([self.data.qpos[idx] for idx in self._joint_qpos_indices])

        n_steps = self.config.interpolation_steps
        for step in range(n_steps + 1):
            alpha = step / n_steps
            alpha = 0.5 * (1 - np.cos(np.pi * alpha))
            interp_joints = current_joints + alpha * (joint_targets - current_joints)

            for i, act_id in enumerate(self._arm_actuator_ids):
                self.data.ctrl[act_id] = interp_joints[i]

            self._step()

        for _ in range(self.config.settling_steps):
            self._step()

        final_pos = self.get_eef_position()
        error = np.linalg.norm(final_pos - target)
        success = bool(error < self.config.position_tolerance)
        if success:
            logger.info(f"Move (joint) completed. Final error: {error:.4f}")
        else:
            logger.warning(f"Move (joint) completed with high error: {error:.4f}")
        return success

    def _move_l_shaped(self, start: np.ndarray, target: np.ndarray) -> bool:
        """Move using an L-shaped trajectory: up → lateral → down.

        For large lateral moves, this prevents the arm from sweeping through
        the workspace and hitting objects.  Each leg uses joint-space
        interpolation (short moves are safe in joint space).
        """
        # Safe transit height: well above all objects to avoid any contact
        safe_z = max(start[2], target[2], 0.60) + 0.02

        logger.info(f"L-shaped move: up to Z={safe_z:.3f}, "
                    f"lateral to [{target[0]:.3f}, {target[1]:.3f}], "
                    f"down to Z={target[2]:.3f}")

        # Leg 1: Lift straight up at current XY
        up_pos = np.array([start[0], start[1], safe_z])
        if not self._move_joint_space(up_pos):
            # If we can't lift at current XY, try moving closer to base first
            logger.warning("L-shaped: can't lift at current XY, trying base-side lift")
            mid_x = (start[0] + 0.15) / 2
            mid_y = start[1] / 2
            mid_pos = np.array([mid_x, mid_y, safe_z])
            if not self._move_joint_space(mid_pos):
                logger.warning("L-shaped: fallback lift also failed, trying direct")
                return self._move_joint_space(target)

        # Leg 2: Move laterally at safe height
        lateral_pos = np.array([target[0], target[1], safe_z])
        if not self._move_joint_space(lateral_pos):
            logger.warning("L-shaped: lateral move failed at safe height")
            # Try anyway
            pass

        # Leg 3: Lower to target Z
        return self._move_joint_space(target)

    # Distance from EEF site to bottom of finger tips (measured from MuJoCo model:
    # EEF site is 6.5cm from gripper_base, finger tips are 8.5cm → delta = 2cm)
    FINGER_CLEARANCE = 0.02  # 2cm below EEF control point

    def place_at(self, target_pos: list[float], target_top_z: float) -> bool:
        """Smart placement: lower as close as safely possible, release, retract.

        Calculates the minimum safe EEF height to avoid finger collision with
        the target surface, lowers to that height centered over the target X/Y,
        opens the gripper gently, then retracts upward.

        Args:
            target_pos: [x, y, z] center of the target object (or surface point)
            target_top_z: Z coordinate of the top surface to place onto

        Returns:
            True if placement completed
        """
        # Minimum EEF Z where finger tips just clear the target surface
        # Add 0.003m (3mm) safety margin — keep release as low as possible
        min_safe_z = target_top_z + self.FINGER_CLEARANCE + 0.003
        approach_z = min_safe_z + 0.06  # approach from 6cm above safe height

        x, y = target_pos[0], target_pos[1]

        logger.info(
            f"Place: target_top={target_top_z:.4f}, safe_z={min_safe_z:.4f}, "
            f"approach_z={approach_z:.4f}, xy=[{x:.4f}, {y:.4f}]"
        )

        # 0. Safe transit: retract near arm base before lateral move.
        # The arm's joint-space trajectory can sweep links through occupied
        # workspace when moving between distant XY positions.  Moving to a
        # safe position near the base first keeps the swept volume small.
        current_pos = self.get_eef_position()
        lateral_dist = ((current_pos[0] - x) ** 2 + (current_pos[1] - y) ** 2) ** 0.5
        if lateral_dist > 0.05:
            safe_transit = [0.15, 0.0, 0.62]
            logger.info(f"Place: lateral move {lateral_dist:.3f}m — "
                        f"routing through safe transit {safe_transit}")
            self.move_to(safe_transit)  # best-effort; ok if slightly off

        # 1. Move above target at approach height
        if not self.move_to([x, y, approach_z]):
            logger.warning("Place: failed to reach approach position")
            return False

        # 2. Lower to minimum safe release height
        if not self.move_to([x, y, min_safe_z]):
            logger.warning("Place: failed to reach release height")
            return False

        # 3. Open gripper gently (shorter settle time for less disturbance)
        logger.info("Place: releasing object")
        for act_id in self._gripper_actuator_ids:
            self.data.ctrl[act_id] = self.config.gripper_open_pos

        # Gentle settle — fewer steps so the arm doesn't push the object
        for _ in range(200):
            self._step()

        self._gripper_open = True

        # 4. Retract upward immediately (before object settles fully)
        self.move_to([x, y, approach_z])

        # 5. Retract to safe position so arm is clear of workspace
        self.retract_to_safe()

        # 6. Let physics settle with arm out of the way
        for _ in range(300):
            self._step()

        logger.info("Place: completed")
        return True

    def retract_to_safe(self) -> bool:
        """Retract the arm to a safe transit position near the base.

        This is a reliable position that avoids sweeping through the workspace
        and knocking over objects. Should be called between pick and place
        operations when moving between distant XY positions.
        """
        safe_pos = [0.15, 0.0, 0.62]
        logger.info(f"Retracting to safe transit position: {safe_pos}")
        return self.move_to(safe_pos)

    # Named observation poses — each provides a different viewpoint for
    # multi-view triangulation.  Camera aims near interaction-zone center
    # (~[0.50, 0.0] on table).  Left/right give ~19cm baseline, 22.6°
    # angular separation, 18-131px disparity at 60° FOV.  All scene
    # objects stay in frame (verified with physics simulation).
    OBSERVE_POSES: dict[str, np.ndarray] = {
        # Center: high, forward-leaning, looking down at IZ center
        "center": np.array([0.0, -0.6, 0.0, -1.2, 0.0, 2.4, 0.0]),
        # Left: base rotated ~29° left, upper arm twisted to keep aim centered
        "left":   np.array([0.5, -0.6, -0.8, -1.2, 0.0, 2.4, 0.0]),
        # Right: mirror of left (j1, j3 negated)
        "right":  np.array([-0.5, -0.6, 0.8, -1.2, 0.0, 2.4, 0.0]),
    }

    # Lateral aim sensitivity: ∆hit_y / ∆j1 ≈ 0.49 (empirically measured).
    # Lateral baseline offset for left/right poses.
    _J1_LATERAL_GAIN = 0.49
    _J1_LR_OFFSET = 0.5    # j1 offset for left/right from center
    _J3_LR_COMPENSATE = -1.6  # j3 ≈ -1.6 * j1_offset to keep aim on target

    def compute_targeted_poses(
        self, target: list[float]
    ) -> dict[str, np.ndarray]:
        """Compute observation poses that aim the camera at a specific 3D point.

        Adjusts j1 (base rotation) so the camera look-ray passes through the
        target's Y coordinate, then adds left/right lateral offset with j3
        compensation to create a triangulation baseline while keeping the
        target centered in frame.

        Args:
            target: [x, y, z] world position to aim at.

        Returns:
            Dict with 'left' and 'right' joint arrays.
        """
        target_y = target[1]

        # Base j1 to aim at target_y
        j1_center = target_y / self._J1_LATERAL_GAIN

        # Left/right: offset j1 for baseline, compensate with j3
        j1_left = j1_center + self._J1_LR_OFFSET
        j3_left = self._J3_LR_COMPENSATE * self._J1_LR_OFFSET  # -0.8

        j1_right = j1_center - self._J1_LR_OFFSET
        j3_right = -self._J3_LR_COMPENSATE * self._J1_LR_OFFSET  # +0.8

        # Base pose template (j2, j4, j5, j6, j7 stay fixed)
        base = self.OBSERVE_POSES["center"].copy()

        left = base.copy()
        left[0] = j1_left
        left[2] = j3_left

        right = base.copy()
        right[0] = j1_right
        right[2] = j3_right

        logger.info(
            f"Targeted poses for [{target[0]:.3f}, {target[1]:.3f}, "
            f"{target[2]:.3f}]: j1_center={j1_center:.3f}, "
            f"j1_left={j1_left:.3f}, j1_right={j1_right:.3f}"
        )

        return {"left": left, "right": right}

    def observe(self, pose: str = "center") -> bool:
        """Move arm to a named observation pose looking down at the workspace.

        The arm moves to a high position with the wrist tilted so the
        end-effector camera points downward at the table.

        Args:
            pose: One of "center", "left", "right" (or "all" handled by
                  observe_multi).  Default "center" for backward compat.

        Returns:
            True if the observation pose was reached successfully.
        """
        if pose not in self.OBSERVE_POSES:
            logger.error(f"Unknown observe pose: {pose}")
            return False

        observe_joints = self.OBSERVE_POSES[pose]

        logger.info(f"Moving to observation pose '{pose}'")

        current_joints = np.array([self.data.qpos[idx] for idx in self._joint_qpos_indices])

        n_steps = self.config.interpolation_steps
        for step in range(n_steps + 1):
            alpha = step / n_steps
            alpha = 0.5 * (1 - np.cos(np.pi * alpha))  # smooth ease
            interp = current_joints + alpha * (observe_joints - current_joints)

            for i, act_id in enumerate(self._arm_actuator_ids):
                self.data.ctrl[act_id] = interp[i]

            self._step()

        for _ in range(self.config.settling_steps):
            self._step()

        final_pos = self.get_eef_position()
        logger.info(f"Observation pose '{pose}' reached. EEF at {final_pos}")
        return True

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


def _euler_to_rotation_matrix(euler: np.ndarray) -> np.ndarray:
    """Convert euler angles (roll, pitch, yaw) to 3x3 rotation matrix."""
    r, p, y = euler
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])


def _rotation_matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to rotation vector (axis * angle).

    Used for computing orientation error in IK.
    """
    # Use Rodrigues' formula inverse
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    angle = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))

    if angle < 1e-6:
        return np.zeros(3)

    if np.pi - angle < 1e-6:
        # Near 180°: extract axis from R + I
        M = R + np.eye(3)
        col = np.argmax(np.sum(M ** 2, axis=0))
        axis = M[:, col]
        axis = axis / np.linalg.norm(axis)
        return axis * angle

    # General case
    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ])
    axis = axis / (2.0 * np.sin(angle))
    return axis * angle
