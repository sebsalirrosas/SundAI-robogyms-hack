"""Mission state machine: from the kitchen spawn to the glass delivered on the desk.

    INICIO -> CAMINAR_A_ENCIMERA -> PARAR_EN_ENCIMERA -> DETECTAR_VASO -> AGARRAR -> LEVANTAR
           -> RETROCEDER -> BRAZO_EN_L -> CAMINAR_A_ESCRITORIO -> MEDIR_MESA -> ACERCARSE_AL_ESCRITORIO
           -> PARAR_EN_ESCRITORIO -> ENTREGAR -> COMPLETADA
    any state that fails -> FALLIDA (the machine stops there and reports why)

Each state is a method returning a StateResult. The machine itself only sequences, times and records them.
"""
import math
import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from mission.config import MissionConfig
from mission.locomotion import Navigator, wrap
from mission.manipulation import carry_guard, place_glass
from mission.runtime import MissionAbort, Robot
from perception.surface import measure_surface
from sim.g1_scene import site_pose
from sim.grasp import RightArmHand, carry_pose_L, detection_from_perception, grasp_glass, lift_glass


class State(Enum):
    INICIO = "inicio"
    CAMINAR_A_ENCIMERA = "caminar a la encimera"
    PARAR_EN_ENCIMERA = "parar frente al vaso"
    DETECTAR_VASO = "detectar el vaso"
    AGARRAR = "agarrar el vaso"
    LEVANTAR = "levantar el vaso"
    RETROCEDER = "retroceder"
    BRAZO_EN_L = "brazo en L"
    CAMINAR_A_ESCRITORIO = "caminar al escritorio"
    MEDIR_MESA = "medir la mesa con la cámara"
    ACERCARSE_AL_ESCRITORIO = "acercarse al escritorio"
    PARAR_EN_ESCRITORIO = "parar en el escritorio"
    ENTREGAR = "entregar el vaso"
    COMPLETADA = "misión completada"
    FALLIDA = "misión fallida"


SEQUENCE = [State.CAMINAR_A_ENCIMERA, State.PARAR_EN_ENCIMERA, State.DETECTAR_VASO, State.AGARRAR,
            State.LEVANTAR, State.RETROCEDER, State.BRAZO_EN_L, State.CAMINAR_A_ESCRITORIO, State.MEDIR_MESA,
            State.ACERCARSE_AL_ESCRITORIO, State.PARAR_EN_ESCRITORIO, State.ENTREGAR]


@dataclass
class StateResult:
    ok: bool
    message: str = ""
    info: dict = field(default_factory=dict)
    warning: bool = False      # ok=True but degraded: the mission goes on (the next state decides)


@dataclass
class StateRecord:
    state: State
    ok: bool
    message: str
    info: dict
    sim_start: float
    sim_duration: float
    wall_duration: float
    warning: bool = False


class Mission:
    def __init__(self, robot: Robot, arm: RightArmHand, perception, cfg: MissionConfig, log=print):
        self.robot, self.arm, self.perc, self.cfg, self.log = robot, arm, perception, cfg, log
        self.nav = Navigator(robot, cfg.nav, log)
        self.m, self.d = robot.m, robot.d
        self.detection = None              # GlassDetection used for the grasp (kept for the delivery)
        self.records: list[StateRecord] = []
        self.final_state = State.INICIO
        self.failure = ""

    # ------------------------------------------------------------------ machine
    def run(self, start: State = State.CAMINAR_A_ENCIMERA, stop_after: State | None = None):
        states = SEQUENCE[SEQUENCE.index(start):]
        if stop_after is not None:
            states = states[:states.index(stop_after) + 1]
        for i, state in enumerate(states, 1):
            self.robot.set_overlay(state=f"{i}/{len(states)}  {state.value}", detail="")
            self.log(f"\n=== [{i}/{len(states)}] {state.name}: {state.value} ===")
            t_sim, t_wall = self.d.time, time.monotonic()
            try:
                result = getattr(self, f"_state_{state.name.lower()}")()
            except MissionAbort as exc:
                result = StateResult(False, str(exc))
            result.info = {k: (v.item() if hasattr(v, "item") else v) for k, v in result.info.items()}
            rec = StateRecord(state, result.ok, result.message, result.info, t_sim, self.d.time - t_sim,
                              time.monotonic() - t_wall, result.warning)
            self.records.append(rec)
            summary = f"{('AVISO' if result.warning else 'OK') if result.ok else 'FALLO'}  {result.message}"
            self.log(f"--> {summary}" + (f"\n    {result.info}" if result.info else ""))
            self.robot.set_overlay(result=f"{state.name}: {summary}")
            if not result.ok:
                self.final_state, self.failure = State.FALLIDA, f"{state.name}: {result.message}"
                self.robot.set_overlay(state=f"FALLIDA en {state.value}", detail=result.message)
                return False
        complete = states[-1] == SEQUENCE[-1]
        self.final_state = State.COMPLETADA if complete else states[-1]
        self.robot.set_overlay(state=State.COMPLETADA.value.upper() if complete else f"detenida tras {states[-1].value}",
                               detail="")
        return True

    # ------------------------------------------------------------------ helpers
    def _walk(self, name, site_or_xy, **kw):
        if isinstance(site_or_xy, str):
            xy, heading = site_pose(self.m, site_or_xy)
            kw.setdefault("heading", heading)
        else:
            xy = site_or_xy
        res = self.nav.walk_to(name, xy, **kw)
        return StateResult(res.ok, res.reason, res.info())

    def _stand(self):
        """Stand still before perceiving / using the arm: GR00T Balance policy, no anchor."""
        self.robot.balance()
        self.robot.wait(self.cfg.stand_settle)
        return "de pie con la política Balance (sin anclaje)"

    def _stop(self, site):
        """Stand still where the walk ended (no correction of the base) and report the error left by the
        walking controller with respect to the stop pose."""
        how = self._stand()
        xy, heading = site_pose(self.m, site)
        r = self.robot
        info = {"error_cm": round(float(np.linalg.norm(np.asarray(xy) - r.xy)) * 100, 1),
                "error_rumbo_deg": round(math.degrees(wrap(math.radians(heading) - r.yaw)), 1)}
        return StateResult(True, f"quieto donde terminó la caminata, {how}", info)

    @staticmethod
    def _from_report(report):
        info = dict(report.info)
        reason = info.pop("reason", "")
        return StateResult(report.ok, reason or ("verificado" if report.ok else "verificación no superada"), info)

    # ------------------------------------------------------------------ states
    def _state_caminar_a_encimera(self):
        c = self.cfg
        res = self.nav.walk_to("paso previo de la cocina", c.kitchen_waypoint, tolerance=c.kitchen_waypoint_tolerance)
        if not res.ok:
            return StateResult(False, res.reason, res.info())
        return self._walk(c.counter_site, c.counter_site, tolerance=c.counter_tolerance)

    def _state_parar_en_encimera(self):
        return self._stop(self.cfg.counter_site)

    def _state_detectar_vaso(self):
        self.robot.wait(0.3)
        res = self.perc.detect()
        self.detection = detection_from_perception(res)
        info = {k: res[k] for k in ("found", "upright", "center", "frame", "radius", "height", "std", "confidence")}
        if not res["found"]:
            return StateResult(False, "el detector no encontró el vaso", info)
        if not res["upright"]:
            return StateResult(False, "el vaso no está de pie", info)
        return StateResult(True, f"vaso a {np.round(res['center_world'], 3).tolist()} (mundo)", info)

    def _state_agarrar(self):
        return self._from_report(grasp_glass(self.arm, self.detection, self.perc))

    def _state_levantar(self):
        return self._from_report(lift_glass(self.arm, perc=self.perc))

    def _state_retroceder(self):
        c = self.cfg
        (x, y), heading = site_pose(self.m, c.back_site)
        back = np.array([x, y]) - c.back_extra * np.array([np.cos(np.radians(heading)), np.sin(np.radians(heading))])
        start = self.robot.xy.copy()
        res = self.nav.walk_to(c.back_site, back, heading=heading, tolerance=c.back_tolerance, backward=True,
                               max_speed=c.back_max_speed, min_speed=c.back_min_speed, guard=carry_guard(self.arm),
                               stall_time=c.back_stall_time)
        self._stand()
        info = {**res.info(), "retrocedio_cm": round(float(np.linalg.norm(self.robot.xy - start)) * 100, 1)}
        if res.stalled:              # the walking policy stopped responding: try the next action anyway
            return StateResult(True, f"{res.reason}; se continúa con BRAZO_EN_L", info, warning=True)
        return StateResult(res.ok, res.reason, info)

    def _state_brazo_en_l(self):
        return self._from_report(carry_pose_L(self.arm, perc=self.perc))

    def _target_xy(self):
        return self.d.site(self.cfg.target_site).xpos[:2].copy()     # only (x, y) of the destination is known

    def _measure_desk(self):
        """Desk height at the destination (x, y), measured with the head depth camera (z is NOT known)."""
        hand_xy = self.arm.site_pose()[0][:2]                       # self-filter: the hand + held glass
        surf = measure_surface(self.perc, self._target_xy(), exclude_xy=[hand_xy])
        sim_z = float(self.d.site(self.cfg.target_site).xpos[2] - 0.001)   # ground truth, reported only
        info = {"mesa_z_medida_m": surf["z"], "mesa_z_puntos": surf["n_points"], "sim_mesa_z_m": round(sim_z, 4)}
        if surf["found"]:
            info["sim_error_mesa_mm"] = round(abs(surf["z"] - sim_z) * 1000, 1)
        return surf, info

    def _state_caminar_a_escritorio(self):
        """Route to a viewpoint ~1.2 m in front of the desk, ending FACING the destination (to measure it)."""
        c, guard = self.cfg, carry_guard(self.arm)
        *route, (view_name, view_xy) = c.route_to_desk
        for name, xy in route:
            res = self.nav.walk_to(name, xy, tolerance=c.waypoint_tolerance, max_speed=c.carry_max_speed, guard=guard)
            if not res.ok:
                return StateResult(False, res.reason, {"tramo": name, **res.info()})
        t = self._target_xy()
        heading = float(np.degrees(np.arctan2(t[1] - view_xy[1], t[0] - view_xy[0])))
        res = self.nav.walk_to(view_name, view_xy, heading=heading, tolerance=c.desk_view_tolerance,
                               max_speed=c.carry_max_speed, guard=guard)
        return StateResult(res.ok, res.reason, {"tramo": view_name, **res.info()})

    def _state_medir_mesa(self):
        """Stop, measure the desk height with the camera and, if needed, raise the glass above it."""
        c = self.cfg
        self._stand()
        surf, info = self._measure_desk()
        if not surf["found"]:
            return StateResult(False, "la cámara no pudo medir la altura de la mesa", info)
        self.desk_z = surf["z"]
        p, R = self.arm.site_pose(self.arm.q_des)
        bottom = p[2] - self.detection.height / 2                  # glass bottom (arm kinematics + detected height)
        raise_by = max(0.0, self.desk_z + c.desk_carry_clearance - bottom)
        if raise_by > 0:
            ik_err, _, track_err, hits = self.arm.move(p + [0, 0, raise_by], R, 1.5)
            if ik_err > 0.01 or track_err > 0.03 or hits:
                return StateResult(False, "no se pudo subir el vaso sobre la mesa",
                                   {**info, "ik_err_mm": round(ik_err * 1000), "touching": hits})
        lost = carry_guard(self.arm)()
        if lost:
            return StateResult(False, lost, info)
        info["vaso_subido_cm"] = round(raise_by * 100, 1)
        return StateResult(True, f"mesa a {self.desk_z:.3f} m (medida)", info)

    def _state_acercarse_al_escritorio(self):
        c = self.cfg
        return self._walk(c.desk_site, c.desk_site, tolerance=c.desk_tolerance, max_speed=c.desk_max_speed,
                          guard=carry_guard(self.arm))

    def _state_parar_en_escritorio(self):
        return self._stop(self.cfg.desk_site)

    def _state_entregar(self):
        """Re-measure the desk from close by (falls back to the MEDIR_MESA value), then place the glass."""
        c = self.cfg
        surf, info = self._measure_desk()
        z = surf["z"] if surf["found"] else getattr(self, "desk_z", None)
        if z is None:
            return StateResult(False, "la cámara no pudo medir la altura de la mesa en el destino", info)
        xy = self._target_xy()
        rep = place_glass(self.arm, np.array([xy[0], xy[1], z]), self.detection.height, self.perc,
                          c.place_clearance, c.place_xy_tolerance, c.place_surface_tolerance)
        res = self._from_report(rep)
        res.info = {**info, **res.info}
        return res
