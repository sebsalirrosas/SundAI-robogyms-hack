"""Mission-level manipulation on top of sim/grasp.py: carry guard and placing the glass on the desk.

Like the grasp, decisions use only signals a real robot also has (head camera, finger encoders, arm
kinematics). Simulator ground truth is reported as `sim_*` info only.
"""
import math

import numpy as np

from sim.grasp import (FINGERS_BLOCKED_MIN, HAND_OPEN, MAX_HAND_TILT, Report, RightArmHand,
                       visual_glass)


def carry_guard(arm: RightArmHand):
    """Returns a function for Navigator.walk_to(guard=...): failure reason if the glass is no longer held."""
    def guard():
        if arm.fingers_blocked() < FINGERS_BLOCKED_MIN:
            return "el vaso ya no está en la mano (los dedos cerraron del todo)"
        tilt = arm.hand_tilt_deg()
        if tilt > 2 * MAX_HAND_TILT:
            return f"la mano se inclinó {tilt:.0f} deg (riesgo de derrame)"
        return None
    return guard


def guarded_descent(arm: RightArmHand, R, max_travel=0.06, speed=0.02, contact_mm=4.0):
    """Lower the hand slowly until it stops following the command (the glass touched the surface).

    Contact = commanded height minus actual height (arm kinematics from the joint encoders) grows more than
    `contact_mm` above its value while moving freely. No simulator contact information is used.
    Returns (touched, travelled_m)."""
    p_cmd = arm.site_pose(arm.q_des)[0].copy()
    z0 = p_cmd[2]
    n = max(1, int(max_travel / (speed * arm.ctrl_dt)))
    lag0 = None
    for k in range(1, n + 1):
        p_cmd[2] = z0 - speed * arm.ctrl_dt * k
        arm.q_des, _, _ = arm.ik(p_cmd, R, arm.q_des)
        arm._tick()
        lag = arm.site_pose()[0][2] - p_cmd[2]          # > 0: the hand stays above the command
        if k <= 10:                                     # free-motion lag (gravity sag, tracking delay)
            lag0 = lag if lag0 is None else 0.5 * (lag0 + lag)
            continue
        if (lag - lag0) * 1000 > contact_mm:
            return True, z0 - p_cmd[2]
    return False, max_travel


def place_glass(arm: RightArmHand, target, glass_height, perc=None, clearance=0.015,
                xy_tol=0.05, surface_tol=0.015) -> Report:
    """Put the held glass on `target` = (x, y, z) and verify it. `z` is the surface height MEASURED with the
    camera (perception/surface.py); the last centimeters are a guarded descent until contact.

    `glass_height` comes from the detector at pick-up time: the grasp site sits at the glass center, so the
    glass bottom is half a height below it (no simulator ground truth needed)."""
    d = arm.d
    target = np.asarray(target, float)
    _, R = arm.site_pose(arm.q_des)
    pel = d.body("g1/pelvis")
    yaw = math.atan2(pel.xmat[3], pel.xmat[0])
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    goal = target + [0, 0, glass_height / 2 + clearance]
    p_now = arm.site_pose(arm.q_des)[0]
    over_z = max(p_now[2], goal[2] + 0.03)          # move over the desk >= 3 cm above the placing height
    steps = (("elevar", np.array([p_now[0], p_now[1], over_z])),
             ("situar sobre el destino", np.array([goal[0], goal[1], over_z])),
             ("bajar", goal + [0, 0, 0.03]))
    for label, point in steps:
        ik_err, _, track_err, hits = arm.move(point, R, 1.6)
        if ik_err > 0.01 or track_err > 0.03 or hits:
            return Report(False, "place", {"reason": f"no se pudo {label}", "ik_err_mm": round(ik_err * 1000),
                                           "track_err_mm": round(track_err * 1000), "touching": hits})
    touched, travelled = guarded_descent(arm, R)
    if not touched:
        return Report(False, "place", {"reason": "bajó 6 cm sin tocar la mesa (¿altura medida errónea?)"})
    arm.move_hand(HAND_OPEN, 0.7, 0.5)
    released = arm.fingers_blocked() < FINGERS_BLOCKED_MIN               # encoders: the hand opened freely
    p_open = arm.site_pose()[0]
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    ik_err, _, track_err, hits = arm.move(p_open - 0.10 * fwd + [0, 0, 0.02], R, 1.2)   # slide the hand off the glass
    if not hits:                                      # ...then to the right, out of the camera's view of the glass
        _, _, _, hits = arm.move(p_open - 0.10 * fwd + 0.15 * right + [0, 0, 0.02], R, 1.0)
    info = {"contacto_tras_bajar_mm": round(travelled * 1000), "mano_liberada": bool(released),
            "retirada_toca": hits or "nada"}
    ok = released and not hits
    if perc is not None:                       # the glass must be standing on the desk at the target
        v = visual_glass(perc, arm, z_surface_hint=target[2])   # desk height measured before placing
        if v is None:
            ok = False; info["vis_found"] = False
        else:
            res = v["raw"]
            err_xy = float(np.linalg.norm(np.array(res["center_world"][:2]) - target[:2]))
            surf_err = abs(res["z_surface_world"] - target[2])
            ok &= bool(res["upright"]) and err_xy < xy_tol and surf_err < surface_tol
            info.update(vis_found=True, vis_de_pie=bool(res["upright"]), vis_error_xy_mm=round(err_xy * 1000),
                        vis_error_superficie_mm=round(surf_err * 1000))
    bottom = d.site("water_glass_bottom").xpos
    info.update(sim_error_xy_mm=round(float(np.linalg.norm(bottom[:2] - target[:2])) * 1000),
                sim_inclinacion_deg=round(arm.glass_tilt_deg(), 1))
    return Report(bool(ok), "place", info)
