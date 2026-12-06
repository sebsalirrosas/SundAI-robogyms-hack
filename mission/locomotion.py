"""Walking to a pose with the unitree_rl_gym policy (controller from sim/delivery_g1.py, locomotion team).

Controller: far from the goal, face the goal and walk; inside `final_heading_radius`, turn to the requested
final heading and correct the remaining offset with forward + lateral velocity (vx, vy). Arrival = inside the
position tolerance AND the heading tolerance for `settle_time` seconds.
"""
import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from mission.config import NavConfig
from mission.runtime import Robot


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass
class WalkResult:
    ok: bool
    reason: str
    position_error: float      # [m]
    heading_error: float       # [deg] (0 if no final heading was requested)
    duration: float            # [s] simulated
    stalled: bool = False      # the walking policy stopped responding (no progress for `stall_time`)

    def info(self):
        return {"error_posicion_cm": round(self.position_error * 100, 1),
                "error_rumbo_deg": round(self.heading_error, 1), "duracion_s": round(self.duration, 1)}


class Navigator:
    def __init__(self, robot: Robot, cfg: NavConfig, log=print):
        self.robot, self.cfg, self.log = robot, cfg, log

    def walk_to(self, name, goal, heading=None, tolerance=0.10, backward=False, max_speed=0.26,
                guard: Optional[Callable[[], Optional[str]]] = None, min_speed=None,
                stall_time=None) -> WalkResult:
        """Walk to `goal` (x, y) [m], optionally ending with `heading` [deg]. `guard()` returns a failure reason
        (e.g. glass lost) or None.
        `backward`: keep `heading` and reverse straight into the goal: no lateral correction (vy = 0) and arrival
        also counts once the goal is passed. `min_speed`: speed floor [m/s] (default cfg.min_speed).
        `stall_time`: if the distance does not improve by 1 cm for this long [s], stop and return stalled=True."""
        r, c = self.robot, self.cfg
        goal = np.asarray(goal, float)
        target = None if heading is None else math.radians(heading)
        if r.holding:
            r.walk()
        t_start = r.d.time
        deadline = t_start + c.timeout_margin + np.linalg.norm(goal - r.xy) / c.nominal_speed
        inside_since, next_log, next_guard = None, r.d.time, r.d.time
        self.log(f"[caminar] {name} -> ({goal[0]:.2f}, {goal[1]:.2f})"
                 + ("" if heading is None else f", rumbo {heading:.0f} deg") + (" (marcha atrás)" if backward else ""))

        def result(ok, reason, stalled=False):
            dist = float(np.linalg.norm(goal - r.xy))
            herr = 0.0 if target is None else math.degrees(wrap(target - r.yaw))
            return WalkResult(ok, reason, dist, herr, r.d.time - t_start, stalled)

        floor = c.min_speed if min_speed is None else min_speed
        best, best_time = float("inf"), r.d.time
        while r.d.time < deadline:
            dx, dy = goal - r.xy
            distance = math.hypot(dx, dy)
            if distance < best - 0.01:
                best, best_time = distance, r.d.time
            elif stall_time is not None and r.d.time - best_time > stall_time:
                r.gait.command[:] = 0
                return result(False, f"la caminata dejó de responder ({distance * 100:.0f} cm de la meta, "
                                     f"sin avanzar en {stall_time:.1f} s)", stalled=True)
            aligned = target is None or abs(wrap(target - r.yaw)) <= math.radians(c.heading_tolerance)
            passed = backward and target is not None and (dx * math.cos(target) + dy * math.sin(target)) > 0
            if (distance <= tolerance or passed) and aligned:
                if target is None and not backward:
                    return result(True, "llegó")
                r.gait.command[:] = 0
                if inside_since is None:
                    inside_since = r.d.time
                elif r.d.time - inside_since >= c.settle_time:
                    return result(True, "llegó")
            else:
                inside_since = None
                direction = math.atan2(dy, dx)
                if backward or (distance <= c.final_heading_radius and target is not None):
                    desired = target
                else:
                    desired = direction
                error = wrap(desired - r.yaw)
                turn = float(np.clip(c.heading_gain * error, -c.max_turn_rate, c.max_turn_rate))
                if abs(error) < math.radians(c.walk_heading_window) and distance > tolerance:
                    speed = float(np.clip(c.speed_gain * distance, floor, max(max_speed, floor)))
                    delta = wrap(direction - r.yaw)                     # goal direction in the robot frame
                    vx = speed * math.cos(delta)
                    vy = float(np.clip(speed * math.sin(delta), -c.max_lateral_speed, c.max_lateral_speed))
                    if backward:                                        # straight back: the policy does not
                        vx, vy = -speed, 0.0                            # track slow back + sideways commands
                else:
                    vx = vy = 0.0
                r.gait.command[:] = [vx, vy, turn]
            r.set_overlay(detail=f"{name}: {distance:.2f} m")
            r.step()
            if guard is not None and r.d.time >= next_guard:
                reason = guard()
                if reason:
                    r.gait.command[:] = 0
                    return result(False, reason)
                next_guard = r.d.time + c.guard_period
            if r.d.time >= next_log:
                self.log(f"    t={r.d.time:5.1f}s  pos=({r.xy[0]:.2f}, {r.xy[1]:.2f})  dist={distance:.2f} m  "
                         f"rumbo={math.degrees(r.yaw):.0f} deg  cmd={np.round(r.gait.command, 2).tolist()}")
                next_log += c.log_period
        r.gait.command[:] = 0
        return result(False, f"tiempo agotado sin llegar a {name}")

    def align(self, xy, heading, duration=0.5, settle=0.25):
        """SIMULATION AID: with the base anchored, slide it to the exact stop pose (removes the few cm / degrees
        left by the walking controller before using the arm). Returns the correction applied."""
        r = self.robot
        if not r.anchored:
            r.hold()
        before = (float(np.linalg.norm(np.asarray(xy) - r.xy)), math.degrees(wrap(math.radians(heading) - r.yaw)))
        mid = r.anchor_mocap
        p0, q0 = r.d.mocap_pos[mid].copy(), r.d.mocap_quat[mid].copy()
        p1 = np.array([xy[0], xy[1], p0[2]])
        a = math.radians(heading) / 2
        q1 = np.array([math.cos(a), 0, 0, math.sin(a)])
        if q0 @ q1 < 0:
            q1 = -q1
        n = max(1, int(duration / 0.02))
        for k in range(1, n + 1):
            u = k / n; u = u * u * (3 - 2 * u)
            r.d.mocap_pos[mid] = (1 - u) * p0 + u * p1
            q = (1 - u) * q0 + u * q1
            r.d.mocap_quat[mid] = q / np.linalg.norm(q)
            r.wait(0.02)
        r.wait(settle)
        return {"correccion_cm": round(before[0] * 100, 1), "correccion_rumbo_deg": round(before[1], 1)}
