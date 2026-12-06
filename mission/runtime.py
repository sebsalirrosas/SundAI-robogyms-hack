"""Robot runtime: physics stepping, leg control (walking policy or standing still), viewer and overlay.

`Robot.step(m, d)` is the single place where physics advances. It is also passed as `step_fn` to the arm
controller (sim/grasp.py), so the legs keep being controlled while the arm moves.
"""
import math
import time
from contextlib import nullcontext

import mujoco
import numpy as np

from mission.config import GaitConfig


class MissionAbort(RuntimeError):
    """Unrecoverable condition (robot fell, viewer closed...)."""


class RobotFell(MissionAbort):
    pass


class ViewerClosed(MissionAbort):
    pass


class GaitPolicy:
    """unitree_rl_gym G1 walking policy: velocity command (vx, vy, wz) -> 12 leg position targets."""

    def __init__(self, m, cfg: GaitConfig):
        import torch                               # imported here: only the walking needs it
        self._torch = torch
        torch.set_num_threads(1)
        if not cfg.policy_path.is_file():
            raise FileNotFoundError(f"walking policy not found: {cfg.policy_path}")
        self.net = torch.jit.load(str(cfg.policy_path), map_location="cpu").eval()
        self.cfg = cfg
        joints = [m.joint(n).id for n in cfg.leg_joints]
        self.qpos_adr = m.jnt_qposadr[joints]
        self.qvel_adr = m.jnt_dofadr[joints]
        self.actuators = np.array([m.actuator(n).id for n in cfg.leg_joints])
        kp, kd = np.array(cfg.kp, float), np.array(cfg.kd, float)
        m.actuator_gainprm[self.actuators, 0] = kp        # Unitree PD gains on the legs
        m.actuator_biasprm[self.actuators, 1] = -kp
        m.actuator_biasprm[self.actuators, 2] = -kd
        self.default = np.array(cfg.default_angles, np.float32)
        self.command = np.zeros(3, np.float32)
        self.action = np.zeros(12, np.float32)
        self.targets = self.default.copy()

    def reset(self, leg_targets):
        self.command[:] = 0
        self.action[:] = 0
        self.targets = np.array(leg_targets, np.float32)

    def update(self, d, base):
        w, x, y, z = base.qpos[3:7]
        gravity = [2 * (w * y - z * x), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)]
        phase = 2 * math.pi * (d.time % self.cfg.gait_period) / self.cfg.gait_period
        obs = np.concatenate((
            base.qvel[3:6] * self.cfg.ang_vel_scale,
            gravity,
            self.command * np.array(self.cfg.cmd_scale, np.float32),
            d.qpos[self.qpos_adr] - self.default,
            d.qvel[self.qvel_adr] * self.cfg.dof_vel_scale,
            self.action,
            [math.sin(phase), math.cos(phase)],
        )).astype(np.float32)
        with self._torch.inference_mode():
            self.action = self.net(self._torch.from_numpy(obs[None])).numpy().reshape(12)
        self.targets = self.default + self.action * self.cfg.action_scale


class Robot:
    """Owns the physics loop. Three leg modes:
    * walking    - the unitree_rl_gym policy drives the legs from `gait.command`
    * balancing  - NVIDIA GR00T-WBC "Balance" policy keeps the robot standing still, NO anchor
                   (legs + waist; the arms stay free for the IK). `holding` is also True in this mode.
    * anchored   - SIMULATION AID: pelvis welded to a mocap anchor and legs frozen (the walking policy has no
                   "stand still": with a zero command it keeps stepping and drifts). Used by the assisted
                   alignment and by `stand_mode="anchor"`."""

    def __init__(self, m, d, gait: GaitPolicy, viewer=None, speed=1.0, min_height=0.48, balance=None):
        self.m, self.d, self.gait = m, d, gait
        self.viewer, self.speed, self.min_height = viewer, speed, min_height
        self.base = d.joint("g1/floating_base_joint")
        self.anchor_eq = m.equality("g1_base_hold").id
        self.anchor_mocap = m.body("g1_base_anchor").mocapid[0]
        self.holding = False                  # True while standing (anchored or balancing)
        self.balancing = False
        self.balance_policy = balance         # mission.balance.BalancePolicy or None
        if balance is not None:               # gains / waist targets to restore when walking again
            self._walk_gains = (m.actuator_gainprm[balance.actuators].copy(), m.actuator_biasprm[balance.actuators].copy())
            self._waist_ctrl = d.ctrl[balance.actuators[12:]].copy()
        self.held_legs = d.qpos[gait.qpos_adr].copy()
        self.n_steps = 0
        self.hooks = []                    # callables(d) run after each step (e.g. camera window)
        self.overlay = ("", "", "")        # (state, detail, last result)
        self._t0_wall, self._t0_sim, self._last_sync = None, None, 0.0

    # ---- pose
    @property
    def xy(self):
        return self.base.qpos[:2].copy()

    @property
    def yaw(self):
        w, x, y, z = self.base.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @property
    def anchored(self):
        return bool(self.d.eq_active[self.anchor_eq])

    # ---- leg modes
    def hold(self):
        """SIMULATION AID - stand still by welding the pelvis where it is and freezing the legs."""
        self._end_balance()
        self.d.mocap_pos[self.anchor_mocap] = self.d.body("g1/pelvis").xpos
        self.d.mocap_quat[self.anchor_mocap] = self.d.body("g1/pelvis").xquat
        self.d.eq_active[self.anchor_eq] = 1
        self.held_legs = self.d.qpos[self.gait.qpos_adr].copy()
        self.gait.reset(self.held_legs)
        self.holding = True

    def balance(self):
        """Stand still with the GR00T-WBC Balance policy (no anchor)."""
        if self.balance_policy is None:
            raise MissionAbort("no balance policy loaded")
        self.d.eq_active[self.anchor_eq] = 0
        if not self.balancing:
            self.balance_policy.reset(self.d)
            self.balance_policy.apply_gains(self.m)
        self.balancing = True
        self.holding = True

    def _end_balance(self):
        if self.balancing:
            bp = self.balance_policy
            self.m.actuator_gainprm[bp.actuators], self.m.actuator_biasprm[bp.actuators] = self._walk_gains
            self.d.ctrl[bp.actuators[12:]] = self._waist_ctrl       # waist back to its walking pose
            self.balancing = False

    def walk(self):
        """Hand the legs to the walking policy."""
        self._end_balance()
        self.d.eq_active[self.anchor_eq] = 0
        self.gait.reset(self.d.qpos[self.gait.qpos_adr])
        self.holding = False

    # ---- physics
    def step(self, m=None, d=None):
        m, d = self.m, self.d
        if self.viewer is not None and not self.viewer.is_running():
            raise ViewerClosed("se cerró el visor")
        if self.balancing:
            if self.n_steps % self.gait.cfg.decimation == 0:          # 50 Hz, like the walking policy
                self.balance_policy.update(d)
            actuators, targets = self.balance_policy.actuators, self.balance_policy.targets
        elif self.holding:
            actuators, targets = self.gait.actuators, self.held_legs
        else:
            if self.n_steps % self.gait.cfg.decimation == 0:
                self.gait.update(d, self.base)
            actuators, targets = self.gait.actuators, self.gait.targets
        with self.viewer.lock() if self.viewer is not None else nullcontext():
            d.ctrl[actuators] = targets
            mujoco.mj_step(m, d)
        self.n_steps += 1
        if not np.isfinite(self.base.qpos).all() or self.base.qpos[2] < self.min_height:
            raise RobotFell(f"el G1 perdió el equilibrio (pelvis a {self.base.qpos[2]:.2f} m)")
        for hook in self.hooks:
            hook(d)
        if self.viewer is not None:
            self._present()

    def wait(self, seconds):
        for _ in range(max(1, int(seconds / self.m.opt.timestep))):
            self.step()

    # ---- viewer
    def set_overlay(self, state=None, detail=None, result=None):
        s, de, r = self.overlay
        self.overlay = (state if state is not None else s, detail if detail is not None else de,
                        result if result is not None else r)

    def _present(self):
        now = time.monotonic()
        if self._t0_wall is None:
            self._t0_wall, self._t0_sim = now, self.d.time
        if now - self._last_sync >= 1 / 30:
            state, detail, result = self.overlay
            self.viewer.set_texts([
                (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 "Estado\nDetalle\nTiempo", f"{state}\n{detail}\n{self.d.time:.1f} s"),
                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "Resultado", result),
            ])
            self.viewer.sync()
            self._last_sync = now
        delay = self._t0_wall + (self.d.time - self._t0_sim) / self.speed - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def idle_until_viewer_closed(self):
        """Keep the final scene alive (standing still) until the user closes the window."""
        if self.viewer is None:
            return
        fallen = self.base.qpos[2] < self.min_height
        if not fallen and not self.holding:
            self.hold()
        try:
            while self.viewer.is_running():
                if fallen:
                    self.viewer.sync(); time.sleep(0.05)
                else:
                    self.step()
        except (ViewerClosed, RobotFell):
            pass
