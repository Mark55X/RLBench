"""Shared helpers of the benchmark tools: environment, snapshot camera, demo replay."""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointPosition
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig


def make_env(headless: bool = True) -> Environment:
    oc = ObservationConfig()
    oc.set_all(False)
    oc.set_all_low_dim(True)
    env = Environment(MoveArmThenGripper(JointPosition(absolute_mode=True), Discrete()), obs_config=oc,
                      headless=headless, robot_setup='panda')
    env.launch()
    return env


class SnapshotCamera:
    """A free camera for pictures of the scene (not one of RLBench's observation cameras)."""

    # Headless CoppeliaSim can leave a vision sensor rendering black for good (seen after DynamicDrema's scan removed
    # its own sensors: the first sensor created next stayed black for the whole episode, 2026-11-29), while a fresh one
    # at the same pose renders fine from its second frame (the same recovery as DynamicDrema's scan,
    # client/coppelia.py SCAN_MAX_RECREATIONS). A lit scene never gives an all-black frame.
    MAX_RECREATIONS = 3

    def __init__(self, eye: Sequence[float] = (1.35, -0.85, 1.55), look_at: Sequence[float] = (0.25, 0.0, 0.85),
                 resolution: Tuple[int, int] = (480, 360), fov_deg: float = 50.0, near: float = 0.05,
                 far: float = 6.0, ortho_size: Optional[float] = None):
        """near / far: clipping planes [m] (a camera far above the table clips the ceiling with its near plane).
        ortho_size: an orthographic camera instead, this many metres across the wider side of the picture (no
        parallax: a point shows at the same place whatever its distance from the camera)."""
        self._spec = (list(resolution), float(fov_deg), float(near), float(far),
                      None if ortho_size is None else float(ortho_size))
        self.recreations = 0
        self.sensor = self._create()
        self.look(eye, look_at)

    def _create(self):
        from pyrep.objects.vision_sensor import VisionSensor
        from pyrep.const import PerspectiveMode, RenderMode
        resolution, fov_deg, near, far, ortho_size = self._spec
        sensor = VisionSensor.create(resolution, view_angle=fov_deg, near_clipping_plane=near, far_clipping_plane=far,
                                     render_mode=RenderMode.OPENGL3, explicit_handling=True)
        if ortho_size is not None:
            sensor.set_perspective_mode(PerspectiveMode.ORTHOGRAPHIC)
            sensor.set_orthographic_size(ortho_size)
        return sensor

    @property
    def resolution(self) -> Tuple[int, int]:
        return tuple(self._spec[0])

    @property
    def ortho_size(self) -> Optional[float]:
        """Metres across the wider side of an orthographic camera, None for a perspective one."""
        return self._spec[4]

    def look(self, eye: Sequence[float], look_at: Sequence[float]) -> None:
        eye, look_at = np.asarray(eye, float), np.asarray(look_at, float)
        z = look_at - eye
        z /= np.linalg.norm(z)
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, eye
        self.sensor.set_matrix(m)

    def capture(self) -> np.ndarray:
        self.sensor.handle_explicitly()
        rgb = self.sensor.capture_rgb()
        for _ in range(self.MAX_RECREATIONS):
            if rgb.mean() * 255.0 >= 1.0:
                break
            m = self.sensor.get_matrix()
            self.sensor.remove()
            self.sensor = self._create()
            self.sensor.set_matrix(m)
            self.recreations += 1
            self.sensor.handle_explicitly()
            self.sensor.capture_rgb()                     # the first frame of a fresh sensor may be black too
            self.sensor.handle_explicitly()
            rgb = self.sensor.capture_rgb()
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def remove(self) -> None:
        self.sensor.remove()


def save_png(img: np.ndarray, path: str) -> None:
    from PIL import Image
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    Image.fromarray(img).save(path)


def montage(images: List[np.ndarray], labels: List[str], cols: int = 3) -> np.ndarray:
    from PIL import Image, ImageDraw
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * w, rows * h), (255, 255, 255))
    for k, (img, label) in enumerate(zip(images, labels)):
        tile = Image.fromarray(img)
        ImageDraw.Draw(tile).text((8, 8), label, fill=(0, 0, 0))
        canvas.paste(tile, ((k % cols) * w, (k // cols) * h))
    return np.asarray(canvas)


from rlbench.dynamic_bench.keyframes import record_static_demo  # noqa: E402  (kept here for the tools)


def replay_open_loop(task_env, demo, max_extra_steps: int = 40, snapshot=None, snapshot_every: int = 0,
                     on_step=None, settle_steps: int = 4, tolerance: float = 0.01) -> Tuple[bool, int, List[np.ndarray]]:
    """
    Plays the joint positions of a static demo open loop (position targets, dynamics on): the 'plan once, execute
    blind' baseline. Each demo pose is held for up to settle_steps steps until every joint is within tolerance [rad]
    (the position controller lags behind the demo, which moved the joints kinematically). Returns (success, steps,
    snapshots).
    """
    shots = []
    success = False
    step = 0
    task = task_env._task
    arm = task.robot.arm
    preroll_done = getattr(task, 'dynbench_preroll_done', None)
    for obs in demo:
        action = np.concatenate([obs.joint_positions, [1.0 if obs.gripper_open > 0.5 else 0.0]])
        # L1, keyframe-triggered obstacle: the robot holds (the scene goes on) until it is at rest
        hold_steps = 0
        while preroll_done is not None and not preroll_done() and hold_steps < 1000:
            task_env._scene.step()
            hold_steps += 1
            if on_step is not None:
                on_step(step)
        try:
            for _ in range(max(1, settle_steps)):
                task_env.step(action)
                if np.max(np.abs(np.asarray(arm.get_joint_positions()) - obs.joint_positions)) < tolerance:
                    break
        except Exception:
            break
        step += 1
        if on_step is not None:
            on_step(step)
        if snapshot is not None and snapshot_every and step % snapshot_every == 0:
            shots.append(snapshot.capture())
        success, _ = task_env._task.success()
        if success:
            break
    hold = np.concatenate([demo[-1].joint_positions, [1.0 if demo[-1].gripper_open > 0.5 else 0.0]])
    for _ in range(0 if success else max_extra_steps):
        task_env.step(hold)
        step += 1
        success, _ = task_env._task.success()
        if success:
            break
    return bool(success), step, shots
