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


def place_glass(arm: RightArmHand, target, glass_height, perc=None, clearance=0.015,
                xy_tol=0.05, surface_tol=0.015) -> Report:
    """Put the held glass on `target` (world point on the desk surface) and verify it.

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
    steps = (("elevar", p_now + [0, 0, 0.10]),
             ("situar sobre el destino", goal + [0, 0, 0.10]),
             ("bajar", goal))
    for label, point in steps:
        ik_err, _, track_err, hits = arm.move(point, R, 1.6)
        if ik_err > 0.01 or track_err > 0.03 or hits:
            return Report(False, "place", {"reason": f"no se pudo {label}", "ik_err_mm": round(ik_err * 1000),
                                           "track_err_mm": round(track_err * 1000), "touching": hits})
    arm.move_hand(HAND_OPEN, 0.7, 0.5)
    released = arm.fingers_blocked() < FINGERS_BLOCKED_MIN               # encoders: the hand opened freely
    p_open = arm.site_pose()[0]
    ik_err, _, track_err, hits = arm.move(p_open - 0.12 * fwd + [0, 0, 0.04], R, 1.2)   # pull the hand back
    info = {"mano_liberada": bool(released), "retirada_toca": hits or "nada"}
    ok = released and not hits
    if perc is not None:                       # the glass must be standing on the desk at the target
        v = visual_glass(perc, arm)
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
