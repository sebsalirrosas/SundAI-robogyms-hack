"""GR00T-WholeBodyControl "Balance" policy (NVIDIA): keeps the G1 standing still, with no anchor.

Pretrained lower-body RL policy of NVIDIA's Decoupled WBC (used in GR00T N1.5/N1.6): it controls the
12 leg joints + 3 waist joints while the arms are free (driven by our IK). Weights and license in
models/policies/gr00t_wbc/ (NVIDIA Open Model License); interface copied from
decoupled_wbc/sim2mujoco/scripts/run_mujoco_gear_wbc.py and g1_gear_wbc.yaml of
https://github.com/NVlabs/GR00T-WholeBodyControl.

Observation per control step (86 values), stacked over the last 6 steps (oldest first) -> 516:
    [0:7]    command: vx*2, vy*2, wz*0.5, pelvis height command, torso roll/pitch/yaw command
    [7:10]   pelvis angular velocity (local frame) * 0.5            (IMU)
    [10:13]  gravity direction in the pelvis frame                  (IMU)
    [13:42]  29 body joint positions - default pose                 (encoders)
    [42:71]  29 body joint velocities * 0.05                        (encoders)
    [71:86]  previous action (15)
Action (15): leg + waist position targets = default + 0.25 * action, tracked by PD at 50 Hz.
"""
from collections import deque

import numpy as np

from mission.config import REPO_ROOT

POLICY_DIR = REPO_ROOT / "models" / "policies" / "gr00t_wbc"

# Joint order of the policy (g1_gear_wbc.xml): legs, waist, left arm, right arm (29 body joints, no fingers).
_LEGS = [f"{s}_{p}_joint" for s in ("left", "right")
         for p in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
_WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
_ARMS = [f"{s}_{p}_joint" for s in ("left", "right")
         for p in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
BODY_JOINTS = _LEGS + _WAIST + _ARMS

DEFAULT_ANGLES = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2 + [0.0, 0.0, 0.0], np.float32)
KP = np.array([150, 150, 150, 200, 40, 40] * 2 + [250, 250, 250], float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5, 5, 5], float)
ACTION_SCALE, ANG_VEL_SCALE, DOF_VEL_SCALE = 0.25, 0.5, 0.05
CMD_SCALE = np.array([2.0, 2.0, 0.5], np.float32)
HISTORY = 6
OBS_DIM = 86


class BalancePolicy:
    """Standing controller for the 12 legs + 3 waist joints of the G1 (prefix `g1/`)."""

    def __init__(self, m, prefix="g1/", height_cmd=0.74, path=POLICY_DIR / "GR00T-WholeBodyControl-Balance.onnx"):
        import onnxruntime as ort                         # imported here: only standing needs it
        if not path.is_file():
            raise FileNotFoundError(f"balance policy not found: {path}")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        joints = [m.joint(prefix + n).id for n in BODY_JOINTS]
        self.qpos_adr = m.jnt_qposadr[joints]
        self.qvel_adr = m.jnt_dofadr[joints]
        self.actuators = np.array([m.actuator(prefix + n).id for n in BODY_JOINTS[:15]])
        base = m.joint(prefix + "floating_base_joint").id
        self.base_qpos, self.base_qvel = m.jnt_qposadr[base], m.jnt_dofadr[base]
        self.defaults = np.zeros(len(BODY_JOINTS), np.float32)
        self.defaults[:15] = DEFAULT_ANGLES
        self.command = np.zeros(7, np.float32)
        self.command[3] = height_cmd
        self.action = np.zeros(15, np.float32)
        self.targets = DEFAULT_ANGLES.copy()
        self.history = deque(maxlen=HISTORY)

    # ---- gains of the 15 controlled actuators (position actuators used as PD)
    def apply_gains(self, m):
        m.actuator_gainprm[self.actuators, 0] = KP
        m.actuator_biasprm[self.actuators, 1] = -KP
        m.actuator_biasprm[self.actuators, 2] = -KD

    def _observation(self, d):
        w, x, y, z = d.qpos[self.base_qpos + 3:self.base_qpos + 7]
        # R^T @ [0, 0, -1]  (same as quat_rotate_inverse in NVIDIA's script; (0, 0, -1) when upright)
        gravity = np.array([2 * (w * y - z * x), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)], np.float32)
        obs = np.zeros(OBS_DIM, np.float32)
        obs[0:3] = self.command[:3] * CMD_SCALE
        obs[3:7] = self.command[3:7]
        obs[7:10] = d.qvel[self.base_qvel + 3:self.base_qvel + 6] * ANG_VEL_SCALE
        obs[10:13] = gravity
        obs[13:42] = d.qpos[self.qpos_adr] - self.defaults
        obs[42:71] = d.qvel[self.qvel_adr] * DOF_VEL_SCALE
        obs[71:86] = self.action
        return obs

    def reset(self, d):
        """Start from the current posture: previous action = current leg/waist pose, history = current obs."""
        q = d.qpos[self.qpos_adr[:15]]
        self.action = ((q - DEFAULT_ANGLES) / ACTION_SCALE).astype(np.float32)
        self.targets = q.astype(np.float32).copy()
        obs = self._observation(d)
        self.history.clear()
        for _ in range(HISTORY):
            self.history.append(obs)

    def update(self, d):
        """One 50 Hz control step: returns the 15 position targets (legs + waist)."""
        self.history.append(self._observation(d))
        x = np.concatenate(self.history)[None, :]
        self.action = self.session.run(None, {self.input_name: x})[0].reshape(15).astype(np.float32)
        self.targets = DEFAULT_ANGLES + ACTION_SCALE * self.action
        return self.targets
