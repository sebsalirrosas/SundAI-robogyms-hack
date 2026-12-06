"""Mission state machine: from the kitchen spawn to the glass delivered on the desk.

    INICIO -> CAMINAR_A_ENCIMERA -> ALINEAR_EN_ENCIMERA -> DETECTAR_VASO -> AGARRAR -> LEVANTAR
           -> RETROCEDER -> BRAZO_EN_L -> CAMINAR_A_ESCRITORIO -> ALINEAR_EN_ESCRITORIO -> ENTREGAR -> COMPLETADA
    any state that fails -> FALLIDA (the machine stops there and reports why)

Each state is a method returning a StateResult. The machine itself only sequences, times and records them.
"""
import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from mission.config import MissionConfig
from mission.locomotion import Navigator
from mission.manipulation import carry_guard, place_glass
from mission.runtime import MissionAbort, Robot
from sim.g1_scene import site_pose
from sim.grasp import RightArmHand, carry_pose_L, detection_from_perception, grasp_glass, lift_glass


class State(Enum):
    INICIO = "inicio"
    CAMINAR_A_ENCIMERA = "caminar a la encimera"
    ALINEAR_EN_ENCIMERA = "alinear frente al vaso"
    DETECTAR_VASO = "detectar el vaso"
    AGARRAR = "agarrar el vaso"
    LEVANTAR = "levantar el vaso"
    RETROCEDER = "retroceder"
    BRAZO_EN_L = "brazo en L"
    CAMINAR_A_ESCRITORIO = "caminar al escritorio"
    ALINEAR_EN_ESCRITORIO = "alinear en el escritorio"
    ENTREGAR = "entregar el vaso"
    COMPLETADA = "misión completada"
    FALLIDA = "misión fallida"


SEQUENCE = [State.CAMINAR_A_ENCIMERA, State.ALINEAR_EN_ENCIMERA, State.DETECTAR_VASO, State.AGARRAR,
            State.LEVANTAR, State.RETROCEDER, State.BRAZO_EN_L, State.CAMINAR_A_ESCRITORIO,
            State.ALINEAR_EN_ESCRITORIO, State.ENTREGAR]


@dataclass
class StateResult:
    ok: bool
    message: str = ""
    info: dict = field(default_factory=dict)


@dataclass
class StateRecord:
    state: State
    ok: bool
    message: str
    info: dict
    sim_start: float
    sim_duration: float
    wall_duration: float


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
                              time.monotonic() - t_wall)
            self.records.append(rec)
            summary = f"{'OK' if result.ok else 'FALLO'}  {result.message}"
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

    def _align(self, site):
        if not self.cfg.assisted_alignment:
            self.robot.hold()
            return StateResult(True, "quieto en el sitio (sin alineación asistida)")
        xy, heading = site_pose(self.m, site)
        info = self.nav.align(xy, heading)
        return StateResult(True, "alineado (ayuda de simulación: desliza la base anclada)", info)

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

    def _state_alinear_en_encimera(self):
        return self._align(self.cfg.counter_site)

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
        res = self.nav.walk_to(c.back_site, back, heading=heading, tolerance=c.back_tolerance, backward=True,
                               max_speed=c.back_max_speed, guard=carry_guard(self.arm))
        self.robot.hold()
        return StateResult(res.ok, res.reason, res.info())

    def _state_brazo_en_l(self):
        return self._from_report(carry_pose_L(self.arm, perc=self.perc))

    def _state_caminar_a_escritorio(self):
        c, guard = self.cfg, carry_guard(self.arm)
        for name, xy in c.route_to_desk:
            res = self.nav.walk_to(name, xy, tolerance=c.waypoint_tolerance, max_speed=c.carry_max_speed, guard=guard)
            if not res.ok:
                return StateResult(False, res.reason, {"tramo": name, **res.info()})
        return self._walk(c.desk_site, c.desk_site, tolerance=c.desk_tolerance, max_speed=c.desk_max_speed,
                          guard=guard)

    def _state_alinear_en_escritorio(self):
        return self._align(self.cfg.desk_site)

    def _state_entregar(self):
        c = self.cfg
        target = self.d.site(c.target_site).xpos.copy()
        rep = place_glass(self.arm, target, self.detection.height, self.perc, c.place_clearance,
                          c.place_xy_tolerance, c.place_surface_tolerance)
        return self._from_report(rep)
