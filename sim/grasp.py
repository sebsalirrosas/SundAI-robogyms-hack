"""Grasp the glass with the G1 right hand (Dex3), verify it, step back and fold the arm into an "L".

Input: the CV detector (perception/glass_perception.py -> GlassPerception.detect(), contract in AGENTS.md).
Phases (each returns a Report):
    grasp_glass(ctl, det, perc)   hand away from the hip -> rise -> fingers forward -> open -> over the counter on
                                  the right side -> behind the glass -> horizontal approach -> close -> VERIFY
    lift_glass(ctl, perc)         raise 6 cm -> VERIFY
    drag_base_to(ctl, xy, perc)   STAND-IN FOR WALKING: drag the base (mocap weld, low foot friction) -> VERIFY
    carry_pose_L(ctl, perc)       90-degree elbow "L", glass upright in front -> VERIFY
    run_pick_sequence(...)        all of the above from stop_counter to stop_counter_back
Verification uses only signals a real robot also has:
    * head camera (perception): the glass top height and its horizontal position vs. the hand. With the glass in
      the hand the detector's z_surface/height/upright are unreliable (it assumes the glass rests on a surface),
      but its TOP height and xy are; in the L posture the glass is at the image border -> not visible.
    * finger encoders: fingers stopped short of the commanded closed pose => something is in the hand.
    * arm kinematics: hand tilt (glass held rigidly => glass tilt), arm tracking error.
Simulator ground truth (contact forces, true glass pose) is only reported as "sim_*" info, never used to decide.

Run headless (from the repo root):  python sim/grasp.py [--fake] [--noise 0.01] [--no-hold]
Watch it in the viewer:            python sim/view_pick.py
"""
import os
import sys
from dataclasses import dataclass, field

import mujoco
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from sim.g1_scene import build_model, reset_to_stand, site_pose  # noqa: E402

ARM_JOINTS = [f"g1/right_{j}_joint" for j in
              ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
HAND_JOINTS = [f"g1/right_hand_{j}_joint" for j in
               ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
#                      th0   th1    th2   ix0  ix1  md0  md1
HAND_OPEN = np.array([0.0, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0])      # aperture ~0.16 m
HAND_CLOSED = np.array([0.0, -1.05, -1.2, 1.4, 1.4, 1.4, 1.4])  # target beyond contact: actuator force limits grip
GRASP_SITE = "g1/right_grasp"         # grasp center on the right hand (defined in the robot model)
PREGRASP_BACK = 0.12                  # pre-grasp distance behind the glass [m]
LIFT_HEIGHT = 0.06                    # [m]
READY_X = 0.07                        # "ready" via-point ahead of the pelvis [m]: fingertips (~0.085 m ahead of the site) stay
                                      # behind the counter edge (0.18 m ahead of the pelvis at stop_counter)
READY_Y = -0.22                       # ... and this far to the right of the pelvis [m], away from the torso
TRACK_TOL = 0.02                      # max |actual - commanded| grasp-site position after a motion [m]
# "L" carry posture: grasp center in the PELVIS frame (x fwd, y left, z up). Upper arm ~vertical,
# forearm ~horizontal forward (elbow ~90 deg), glass upright in front of the right side of the torso.
CARRY_L_PELVIS = np.array([0.28, -0.16, 0.11])
MAX_REACH = 0.46                      # shoulder -> glass center [m] (arm ~0.48 m)
FINGERS_BLOCKED_MIN = 0.3             # [rad] fingers this far from the closed target => an object is in the hand
MAX_HAND_TILT = 10.0                  # [deg] tilt of the hand's vertical axis (= glass axis when held)
VIS_XY_TOL = 0.03                     # [m] detected glass xy vs. grasp site (detector is biased ~1.5 cm by the fingers)
VIS_TOP_TOL = 0.015                   # [m] tolerance on the detected glass top height
DRAG_FOOT_FRICTION = 0.02             # foot friction while dragging (feet slide instead of the legs bending)


@dataclass
class GlassDetection:
    """Contract with the CV detector (see AGENTS.md). Positions in `frame` ("world" or a body name)."""
    found: bool
    center: np.ndarray                 # glass CENTER (not front surface) [m]
    frame: str = "g1/pelvis"
    radius: float = 0.036
    height: float = 0.12
    z_surface: float | None = None     # height of the supporting surface, same frame as center
    upright: bool = True
    std: float = 0.01                  # position uncertainty [m]
    stamp: float = 0.0


@dataclass
class Report:
    ok: bool
    phase: str
    info: dict = field(default_factory=dict)

    def __str__(self):
        kv = "  ".join(f"{k}={v}" for k, v in self.info.items())
        return f"[{'OK' if self.ok else 'FAIL'}] {self.phase}: {kv}"


# ----------------------------------------------------------------------------- helpers
def _min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def _quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9)); return q


def _mat(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)


def _slerp(q0, q1, s):
    if np.dot(q0, q1) < 0:
        q1 = -q1
    dot = np.clip(np.dot(q0, q1), -1, 1)
    if dot > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        th = np.arccos(dot)
        q = (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def _yaw_R(R):
    """Rotation about z only, keeping the heading of R (robot frames are ~level)."""
    yaw = np.arctan2(R[1, 0], R[0, 0]); c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def to_world(m, d, det: GlassDetection):
    """(center_world, z_surface_world) from a detection expressed in any frame."""
    c = np.asarray(det.center, float)
    zs = det.z_surface
    if det.frame != "world":
        b = d.body(det.frame); R = b.xmat.reshape(3, 3)
        c = b.xpos + R @ c
        if zs is not None:  # surface height given in that frame: convert the point below the center
            zs = (b.xpos + R @ np.array([det.center[0], det.center[1], det.z_surface]))[2]
    return c, zs


# ----------------------------------------------------------------------------- controller
class RightArmHand:
    """Position-controls the right arm (Cartesian, via damped-least-squares IK) and the Dex3 hand."""

    def __init__(self, m, d, ctrl_dt=0.02, step_fn=None):
        self.m, self.d, self.ctrl_dt = m, d, ctrl_dt
        self.step_fn = step_fn or mujoco.mj_step
        self.n_sub = max(1, int(round(ctrl_dt / m.opt.timestep)))
        jid = [m.joint(n).id for n in ARM_JOINTS]
        hid = [m.joint(n).id for n in HAND_JOINTS]
        self.arm_q = np.array([m.jnt_qposadr[j] for j in jid]); self.arm_v = np.array([m.jnt_dofadr[j] for j in jid])
        self.hand_q = np.array([m.jnt_qposadr[j] for j in hid])
        act_of = {m.actuator_trnid[i, 0]: i for i in range(m.nu)}
        self.arm_act = np.array([act_of[j] for j in jid]); self.hand_act = np.array([act_of[j] for j in hid])
        self.arm_lo, self.arm_hi = m.jnt_range[jid].T
        self.site = m.site(GRASP_SITE).id
        self.glass_body = m.body("water_glass").id
        self.glass_geom = m.geom("water_glass_geom").id
        self.d_ik = mujoco.MjData(m)
        self.q_des = d.qpos[self.arm_q].copy()
        self.hand_des = d.qpos[self.hand_q].copy()

    # --- base hold (manipulation development only)
    def hold_base(self, on=True):
        m, d = self.m, self.d
        mid = m.body("g1_base_anchor").mocapid[0]
        d.mocap_pos[mid] = d.body("g1/pelvis").xpos
        d.mocap_quat[mid] = d.body("g1/pelvis").xquat
        d.eq_active[m.equality("g1_base_hold").id] = int(on)

    # --- kinematics
    def site_pose(self, qpos=None):
        """World pose (p, R) of the grasp site for the current state, or for `qpos` (arm joints only)."""
        if qpos is None:
            return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()
        di = self.d_ik
        di.qpos[:] = self.d.qpos; di.qpos[self.arm_q] = qpos
        mujoco.mj_kinematics(self.m, di)
        return di.site_xpos[self.site].copy(), di.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=30, w_rot=0.35, damping=0.03, tol=1e-4):
        m, di = self.m, self.d_ik
        q = q0.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            di.qpos[:] = self.d.qpos; di.qpos[self.arm_q] = q
            mujoco.mj_kinematics(m, di); mujoco.mj_comPos(m, di)
            pc, Rc = di.site_xpos[self.site], di.site_xmat[self.site].reshape(3, 3)
            e_p = p - pc
            e_r = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            e = np.r_[e_p, w_rot * e_r]
            if np.linalg.norm(e) < tol:
                break
            mujoco.mj_jacSite(m, di, jp, jr, self.site)
            J = np.r_[jp[:, self.arm_v], w_rot * jr[:, self.arm_v]]
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            q = np.clip(q + dq, self.arm_lo, self.arm_hi)
        return q, float(np.linalg.norm(e_p)), float(np.degrees(np.linalg.norm(e_r) * 2))

    def ik_global(self, p, R, q_ref, n_starts=40, seed=0):
        """Multi-start IK (escapes local minima); among exact solutions returns the one closest to q_ref."""
        rng = np.random.default_rng(seed)
        best = None
        for i in range(n_starts):
            q0 = q_ref.copy() if i == 0 else rng.uniform(self.arm_lo, self.arm_hi)
            q, ep, er = self.ik(p, R, q0, iters=200)
            cost = (ep > 1e-3 or er > 0.5) * 1e3 + np.linalg.norm(q - q_ref)
            if best is None or cost < best[0]:
                best = (cost, q, ep, er)
        return best[1], best[2], best[3]

    # --- execution
    def _tick(self):
        self.d.ctrl[self.arm_act] = self.q_des
        self.d.ctrl[self.hand_act] = self.hand_des
        for _ in range(self.n_sub):
            self.step_fn(self.m, self.d)

    def move(self, p_goal, R_goal, duration=2.0, hand_goal=None, settle=0.3, abort_on_contact=True):
        """Min-jerk Cartesian motion of the grasp site (position + orientation) to (p_goal, R_goal).
        Returns (ik_pos_err, ik_rot_err_deg, tracking_err, new_contacts)."""
        p0, R0 = self.site_pose(self.q_des)
        q0q, q1q = _quat(R0), _quat(R_goal)
        h0 = self.hand_des.copy()
        base = set(self.env_contacts())
        n = max(1, int(duration / self.ctrl_dt))
        err, hits = (0.0, 0.0), []
        for k in range(1, n + 1):
            s = _min_jerk(k / n)
            self.q_des, ep, er = self.ik(p0 + s * (p_goal - p0), _mat(_slerp(q0q, q1q, s)), self.q_des)
            err = (ep, er)
            if hand_goal is not None:
                self.hand_des = h0 + s * (np.asarray(hand_goal) - h0)
            self._tick()
            hits = sorted(set(self.env_contacts()) - base)
            if hits and abort_on_contact:
                break
        else:
            for _ in range(int(settle / self.ctrl_dt)):
                self._tick()
            hits = sorted(set(self.env_contacts()) - base)
        track = float(np.linalg.norm(self.site_pose()[0] - p_goal))   # actual vs commanded (blocked arm?)
        return err[0], err[1], track, hits

    def move_joint(self, q_goal, duration=2.0, hand_goal=None, settle=0.3, abort_on_contact=True):
        """Min-jerk joint-space motion of the arm. Returns the list of contacts found on the way (if any)."""
        q0, h0 = self.q_des.copy(), self.hand_des.copy()
        base = set(self.env_contacts())                 # contacts already present at the start are not new
        n = max(1, int(duration / self.ctrl_dt))
        for k in range(1, n + 1):
            s = _min_jerk(k / n)
            self.q_des = q0 + s * (q_goal - q0)
            if hand_goal is not None:
                self.hand_des = h0 + s * (np.asarray(hand_goal) - h0)
            self._tick()
            hits = sorted(set(self.env_contacts()) - base)
            if hits and abort_on_contact:
                return hits
        for _ in range(int(settle / self.ctrl_dt)):
            self._tick()
        return sorted(set(self.env_contacts()) - base)

    def move_hand(self, hand_goal, duration=0.8, settle=0.4):
        h0 = self.hand_des.copy(); n = max(1, int(duration / self.ctrl_dt))
        for k in range(1, n + 1):
            self.hand_des = h0 + _min_jerk(k / n) * (np.asarray(hand_goal) - h0)
            self._tick()
        for _ in range(int(settle / self.ctrl_dt)):
            self._tick()

    def hold(self, seconds):
        for _ in range(int(seconds / self.ctrl_dt)):
            self._tick()

    # --- sensing (simulation proxies)
    def hand_contacts(self):
        """Normal force [N] on the glass from thumb / fingers / palm (proxy for tactile sensing)."""
        m, d = self.m, self.d
        f = {"thumb": 0.0, "fingers": 0.0, "palm": 0.0}
        fr = np.zeros(6)
        for i, c in enumerate(d.contact[:d.ncon]):
            if self.glass_geom not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == self.glass_geom else c.geom1
            name = m.body(m.geom_bodyid[other]).name
            if not name.startswith("g1/right_"):
                continue
            mujoco.mj_contactForce(m, d, i, fr)
            key = "thumb" if "thumb" in name else ("fingers" if ("index" in name or "middle" in name) else "palm")
            f[key] += abs(fr[0])
        return f

    def glass_in_site(self):
        """Glass position expressed in the grasp-site frame (to measure slip)."""
        p, R = self.site_pose()
        return R.T @ (self.d.xpos[self.glass_body] - p)

    def env_contacts(self, include_glass=None):
        """What the hand (and, if held, the glass) touches: office geoms or other robot bodies (torso, legs...).
        include_glass=None -> include the glass only while it is in the hand (it rests on the counter otherwise)."""
        if include_glass is None:
            f = self.hand_contacts(); include_glass = f["thumb"] > 0 and f["fingers"] > 0
        m, d = self.m, self.d
        hits = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
            mine = lambda b: b.startswith("g1/right_hand") or b.startswith("g1/right_wrist") or (include_glass and b == "water_glass")
            env = lambda b: not mine(b) and not (b.startswith("g1/right_") and ("shoulder" in b or "elbow" in b))
            if "water_glass" in (b1, b2) and (b1.startswith("g1/right_") or b2.startswith("g1/right_")):
                continue                                  # the grasp itself
            if mine(b1) and mine(b2):
                continue
            if (mine(b1) and env(b2)) or (mine(b2) and env(b1)):
                hits.add(m.geom(c.geom2 if mine(b1) else c.geom1).name or (b2 if mine(b1) else b1))
        return sorted(hits)

    def fingers_blocked(self):
        """[rad] how far the fingers stopped from the commanded closed pose (finger ENCODERS)."""
        return float(np.max(np.abs(self.d.qpos[self.hand_q] - self.hand_des)))

    def hand_tilt_deg(self):
        """[deg] tilt of the grasp frame's vertical axis (arm KINEMATICS; equals the glass tilt when held)."""
        z = self.d.site_xmat[self.site].reshape(3, 3)[:, 2]
        return float(np.degrees(np.arccos(np.clip(z[2], -1, 1))))

    def glass_tilt_deg(self):
        """Ground truth (simulation only)."""
        z = self.d.xmat[self.glass_body].reshape(3, 3)[:, 2]
        return float(np.degrees(np.arccos(np.clip(z[2], -1, 1))))


# ----------------------------------------------------------------------------- phases
def grasp_glass(ctl: RightArmHand, det: GlassDetection, perc=None):
    """`det` = detection to grasp; `perc` (optional GlassPerception) = re-detect to VERIFY after closing."""
    m, d = ctl.m, ctl.d
    if not det.found or not det.upright:
        return Report(False, "grasp", {"reason": "glass not found or not upright"})
    top0 = (to_world(m, d, det)[1] or 0.0) + det.height if det.z_surface is not None else None
    if perc is not None and top0 is None:
        v0 = visual_glass(perc, ctl); top0 = v0["top"] if v0 else 0.0
    c, zs = to_world(m, d, det)
    R_base = _yaw_R(d.body("g1/pelvis").xmat.reshape(3, 3))       # hand axes = robot axes (fingers forward)
    fwd = R_base[:, 0]
    reach = np.linalg.norm(c - d.body("g1/right_shoulder_pitch_link").xpos)
    if reach > MAX_REACH:
        return Report(False, "grasp", {"reason": f"out of reach ({reach:.2f} m > {MAX_REACH} m): walk closer"})
    z_g = c[2] if zs is None else max(c[2], zs + 0.05)               # keep the lower finger above the surface
    target = np.array([c[0], c[1], z_g])
    pel = d.body("g1/pelvis").xpos.copy()
    rel = R_base.T @ (target - pel)                                  # target in the (yaw-only) pelvis frame
    via = lambda x, y, z: pel + R_base @ np.array([x, y, z])
    # (the hand stays as it is until the ready pose: the OPEN thumb sticks out and hits the hip when hanging)
    # 1) ready: right side, behind the counter edge, fingers forward. Cartesian (seeded IK); if the seeded
    #    IK ends in a local minimum, finish with a short joint-space move to a multi-start IK solution.
    ready = via(READY_X, min(rel[1], READY_Y), rel[2])
    p_now, R_now = ctl.site_pose(ctl.q_des)                          # 0) clear the hip: forward/out/up, same orientation
    e = ctl.move(p_now + R_base @ np.array([0.10, -0.06, 0.08]), R_now, 1.0)
    if not e[3]:   # 0b) rise close to the body, fingers half-way (45 deg down): tips stay behind the counter edge
        R_half = _mat(_slerp(_quat(ctl.site_pose(ctl.q_des)[1]), _quat(R_base), 0.5))
        e = ctl.move(via(0.02, min(rel[1], READY_Y) - 0.03, rel[2]), R_half, 1.2)
    if not e[3]:   # 1) rotate fingers forward above the counter height
        e = ctl.move(ready, R_base, 1.0)
    if e[3]:
        return Report(False, "grasp", {"reason": "collision moving to ready", "touching": e[3]})
    if e[0] > 0.005:
        q_ready, ep, _ = ctl.ik_global(ready, R_base, ctl.q_des)
        hits = ctl.move_joint(q_ready, 1.0) if ep < 0.005 else ["unreachable"]
        if hits:
            return Report(False, "grasp", {"reason": "ready pose not reached", "touching": hits})
    ctl.move_hand(HAND_OPEN, 0.6, 0.1)                               # open the hand away from the body
    if ctl.env_contacts():
        return Report(False, "grasp", {"reason": "collision opening the hand", "touching": ctl.env_contacts()})
    # 2) forward over the surface (still on the right side), 3) sideways to pre-grasp behind the glass,
    # 4) horizontal approach. Forward-then-sideways keeps the wrist (0.15 m behind the site) off the torso.
    y_side = min(rel[1], READY_Y)
    steps = [via(rel[0] - PREGRASP_BACK, y_side, rel[2]), via(rel[0] - PREGRASP_BACK, rel[1], rel[2]), target]
    for i, goal in enumerate(steps):
        e = ctl.move(goal, R_base, 1.5)
        hits = e[3]
        if e[0] > 0.005 or e[2] > TRACK_TOL or hits:
            return Report(False, "grasp", {"reason": f"approach step {i + 1}/3 failed", "ik_err_mm": round(e[0] * 1000, 1),
                                           "track_err_mm": round(e[2] * 1000, 1), "touching": hits})
    ctl.move_hand(HAND_CLOSED, 1.0, 0.5)
    blocked = ctl.fingers_blocked()
    info = {"fingers_blocked_rad": round(blocked, 2), "reach_m": round(float(reach), 3)}
    ok = blocked > FINGERS_BLOCKED_MIN
    if perc is not None:            # the glass must still be standing where it was, between the fingers
        v = visual_glass(perc, ctl)
        ok &= v is not None and abs(v["top"] - top0) < VIS_TOP_TOL and v["dxy"] < VIS_XY_TOL
        info.update(_vis_info(v, top0))
    f = ctl.hand_contacts()
    info.update(sim_force_thumb_N=round(f["thumb"], 1), sim_force_fingers_N=round(f["fingers"], 1))
    return Report(bool(ok), "grasp", info)


# ----------------------------------------------------------------------------- perception helpers
def detection_from_perception(res: dict) -> GlassDetection:
    """perception GlassPerception.detect() dict -> GlassDetection."""
    if not res or not res.get("found"):
        return GlassDetection(False, np.zeros(3))
    return GlassDetection(True, np.array(res["center"], float), res["frame"], res["radius"], res["height"],
                          res["z_surface"], bool(res["upright"]), res["std"], res["stamp"])


def visual_glass(perc, ctl, z_surface_hint=None):
    """Re-detect the glass: {'top': glass top height [m, world], 'dxy': horizontal distance to the grasp site [m]}.
    Only the TOP and xy are used: with the glass in the hand the detector's surface/height/upright are biased."""
    r = perc.detect(z_surface_hint)
    if not r["found"]:
        return None
    site = ctl.site_pose()[0]
    return {"top": r["z_surface_world"] + r["height"],
            "dxy": float(np.linalg.norm(np.array(r["center_world"][:2]) - site[:2])), "raw": r}


def _vis_info(v, top_ref=None):
    if v is None:
        return {"vis_found": False}
    out = {"vis_found": True, "vis_dxy_mm": round(v["dxy"] * 1000)}
    if top_ref is not None:
        out["vis_top_change_mm"] = round((v["top"] - top_ref) * 1000)
    return out


# ----------------------------------------------------------------------------- phases (cont.)
def lift_glass(ctl: RightArmHand, height=LIFT_HEIGHT, perc=None):
    d = ctl.d
    z0, rel0 = d.xpos[ctl.glass_body][2], ctl.glass_in_site()
    v0 = visual_glass(perc, ctl) if perc is not None else None
    p, R = ctl.site_pose(ctl.q_des)
    e = ctl.move(p + [0, 0, height], R, 1.5, settle=0.5)
    blocked, tilt = ctl.fingers_blocked(), ctl.hand_tilt_deg()
    ok = blocked > FINGERS_BLOCKED_MIN and tilt < MAX_HAND_TILT and e[2] < TRACK_TOL and not e[3]
    info = {"fingers_blocked_rad": round(blocked, 2), "hand_tilt_deg": round(tilt, 1)}
    if perc is not None:            # the glass top must have risen with the hand
        v = visual_glass(perc, ctl)
        ok &= v0 is not None and v is not None and v["top"] - v0["top"] > 0.7 * height and v["dxy"] < VIS_XY_TOL
        info.update(_vis_info(v, v0["top"] if v0 else None))
    info.update(sim_rise_mm=round((d.xpos[ctl.glass_body][2] - z0) * 1000, 1),
                sim_slip_mm=round(float(np.linalg.norm(ctl.glass_in_site() - rel0)) * 1000, 1),
                sim_glass_tilt_deg=round(ctl.glass_tilt_deg(), 1))
    return Report(bool(ok), "lift", info)


def drag_base_to(ctl: RightArmHand, xy, duration=3.0, perc=None):
    """STAND-IN FOR THE WALKING POLICY: drags the welded base to `xy` (same heading) with the arm frozen.
    Foot friction is lowered during the drag so the feet slide along instead of the legs bending."""
    m, d = ctl.m, ctl.d
    if not d.eq_active[m.equality("g1_base_hold").id]:
        ctl.hold_base(True)
    mid = m.body("g1_base_anchor").mocapid[0]
    feet = [i for i in range(m.ngeom) if "ankle_roll" in m.body(m.geom_bodyid[i]).name and m.geom_contype[i]]
    fr0 = m.geom_friction[feet].copy()
    rel0 = ctl.glass_in_site()
    v0 = visual_glass(perc, ctl) if perc is not None else None
    p0 = d.mocap_pos[mid].copy(); p1 = np.array([xy[0], xy[1], p0[2]])
    m.geom_friction[feet, 0] = DRAG_FOOT_FRICTION
    try:
        n = max(1, int(duration / ctl.ctrl_dt))
        for k in range(1, n + 1):
            d.mocap_pos[mid] = p0 + _min_jerk(k / n) * (p1 - p0)
            ctl._tick()
        ctl.hold(0.4)
    finally:
        m.geom_friction[feet] = fr0
    ctl.hold(0.2)
    blocked, tilt = ctl.fingers_blocked(), ctl.hand_tilt_deg()
    err = float(np.linalg.norm(d.body("g1/pelvis").xpos[:2] - p1[:2]))
    hits = ctl.env_contacts()
    ok = blocked > FINGERS_BLOCKED_MIN and tilt < MAX_HAND_TILT and err < 0.02 and not hits
    info = {"base_err_mm": round(err * 1000, 1), "fingers_blocked_rad": round(blocked, 2), "hand_tilt_deg": round(tilt, 1),
            "touching": hits or "nothing"}
    if perc is not None:            # still in the hand, same height
        v = visual_glass(perc, ctl)
        ok &= v is not None and v0 is not None and abs(v["top"] - v0["top"]) < VIS_TOP_TOL and v["dxy"] < VIS_XY_TOL
        info.update(_vis_info(v, v0["top"] if v0 else None))
    info.update(sim_slip_mm=round(float(np.linalg.norm(ctl.glass_in_site() - rel0)) * 1000, 1))
    return Report(bool(ok), "drag_back", info)


def carry_pose_L(ctl: RightArmHand, duration=2.5, hold=1.0, perc=None):
    """Needs >= 0.20 m of retreat from stop_counter (site stop_counter_back = 0.25 m)."""
    m, d = ctl.m, ctl.d
    pel = d.body("g1/pelvis"); Rp = _yaw_R(pel.xmat.reshape(3, 3))
    rel0 = ctl.glass_in_site()
    e = ctl.move(pel.xpos + Rp @ CARRY_L_PELVIS, Rp, duration, settle=0.3)
    ctl.hold(hold)
    sh, el, wr = (d.body(f"g1/right_{b}").xpos for b in ("shoulder_pitch_link", "elbow_link", "wrist_yaw_link"))
    up, fo = el - sh, wr - el
    elbow = float(np.degrees(np.arccos(np.dot(-up, fo) / np.linalg.norm(up) / np.linalg.norm(fo))))
    fore_pitch = float(np.degrees(np.arcsin(fo[2] / np.linalg.norm(fo))))
    blocked, tilt, hits = ctl.fingers_blocked(), ctl.hand_tilt_deg(), sorted(set(e[3]) | set(ctl.env_contacts()))
    ok = blocked > FINGERS_BLOCKED_MIN and tilt < MAX_HAND_TILT and not hits and e[2] < TRACK_TOL
    info = {"elbow_angle_deg": round(elbow), "forearm_pitch_deg": round(fore_pitch), "fingers_blocked_rad": round(blocked, 2),
            "hand_tilt_deg": round(tilt, 1), "touching": hits or "nothing"}
    if perc is not None:            # informative only: in the L the glass sits at the image border
        info.update(_vis_info(visual_glass(perc, ctl)))
    info.update(sim_slip_mm=round(float(np.linalg.norm(ctl.glass_in_site() - rel0)) * 1000, 1),
                sim_glass_tilt_deg=round(ctl.glass_tilt_deg(), 1),
                sim_glass_height_m=round(float(d.xpos[ctl.glass_body][2]), 3))
    return Report(bool(ok), "carry_L", info)


def run_pick_sequence(m, d, ctl, perc=None, det=None, log=print, pause=0.5):
    """stop_counter: detect -> grasp -> lift -> drag to stop_counter_back -> L. Stops at the first failure."""
    from sim.g1_scene import site_pose as _site_pose
    reports = []

    def done(r):
        reports.append(r); log(str(r)); ctl.hold(pause)
        return r.ok

    if det is None:
        res = perc.detect()
        log(f"[detector] found={res['found']} center({res['frame']})={res['center']} r={res['radius']} "
            f"h={res['height']} upright={res['upright']} std={res['std']}")
        det = detection_from_perception(res)
    if not done(grasp_glass(ctl, det, perc)):
        return reports
    if not done(lift_glass(ctl, perc=perc)):
        return reports
    if not done(drag_base_to(ctl, _site_pose(m, "stop_counter_back")[0], perc=perc)):
        return reports
    done(carry_pose_L(ctl, perc=perc))
    return reports


# ----------------------------------------------------------------------------- demo
def fake_detection(m, d, noise=0.0, rng=None):
    """Stand-in for the CV detector: ground truth (+ optional noise), returned in the PELVIS frame."""
    rng = rng or np.random.default_rng(0)
    pel = d.body("g1/pelvis"); R = pel.xmat.reshape(3, 3)
    c = d.xpos[m.body("water_glass").id] + rng.normal(0, noise, 3) * [1, 1, 0.5]
    zs = 0.92
    c_p = R.T @ (c - pel.xpos)
    zs_p = (R.T @ (np.array([c[0], c[1], zs]) - pel.xpos))[2]
    return GlassDetection(True, c_p, "g1/pelvis", 0.036, 0.12, zs_p, True, max(noise, 0.002))


if __name__ == "__main__":
    import argparse
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tools"))
    from pngio import write_png

    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="ground-truth detection instead of the OpenCV detector")
    ap.add_argument("--noise", type=float, default=0.0, help="std [m] added to the --fake detection")
    ap.add_argument("--no-hold", action="store_true", help="do not weld the base for the grasp (the drag welds it)")
    args = ap.parse_args()

    m = build_model(); d = mujoco.MjData(m)
    reset_to_stand(m, d, *site_pose(m, "stop_counter"))
    ctl = RightArmHand(m, d)
    ctl.hold_base(not args.no_hold)
    ctl.hold(0.3)
    if args.fake:
        reports = run_pick_sequence(m, d, ctl, None, fake_detection(m, d, args.noise), pause=0.2)
    else:
        from perception.glass_perception import GlassPerception
        reports = run_pick_sequence(m, d, ctl, GlassPerception(m, d), pause=0.2)
    out = os.path.join(os.path.dirname(__file__), "renders")
    rnd = mujoco.Renderer(m, 600, 800)
    cam = mujoco.MjvCamera(); cam.lookat[:] = d.xpos[m.body("water_glass").id]
    cam.distance, cam.azimuth, cam.elevation = 1.4, 135, -12
    rnd.update_scene(d, camera=cam); write_png(os.path.join(out, "g1_grasp_result.png"), rnd.render())
    print("render: sim/renders/g1_grasp_result.png")
    sys.exit(0 if len(reports) == 4 and all(r.ok for r in reports) else 1)
