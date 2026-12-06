"""Command-line entry point: build the office + G1, run the mission state machine, show it in the viewer.

    python -m mission                     # full mission in the MuJoCo viewer
    python -m mission --headless          # same, without window (CI / quick checks)
    python -m mission --help              # all options
"""
import argparse
import logging
import math
import sys
from contextlib import nullcontext
from pathlib import Path

import mujoco
import mujoco.viewer

from mission.config import MissionConfig, GaitConfig
from mission.runtime import GaitPolicy, Robot
from mission.states import SEQUENCE, Mission, State

log = logging.getLogger("mission")


def parse_args(argv=None):
    names = [s.name for s in SEQUENCE]
    p = argparse.ArgumentParser(prog="python -m mission",
                                description="G1 lleva un vaso de agua de la cocina al escritorio (MuJoCo).")
    p.add_argument("--headless", action="store_true", help="sin ventana (solo consola)")
    p.add_argument("--speed", type=float, default=1.0, help="velocidad de reproducción en el visor (1 = tiempo real)")
    p.add_argument("--from-counter", action="store_true",
                   help="empezar de pie en stop_counter (salta la caminata inicial)")
    p.add_argument("--stop-after", choices=names, help="detener la misión después de este estado")
    p.add_argument("--no-assist", action="store_true",
                   help="sin alineación asistida en las paradas (muestra el error real de la caminata)")
    p.add_argument("--high-desk", action="store_true",
                   help="escena de validación con el escritorio elevado a 0.85 m (sim/office_g1_highdesk.xml)")
    p.add_argument("--anchor-stand", action="store_true",
                   help="quedarse quieto anclando la pelvis (ayuda de simulación) en vez de la política Balance")
    p.add_argument("--cam", action="store_true", help="ventana extra con la cámara del robot y la detección")
    p.add_argument("--policy", type=Path, default=None, help="ruta alternativa a la política de caminata (motion.pt)")
    args = p.parse_args(argv)
    if not math.isfinite(args.speed) or args.speed <= 0:
        p.error("--speed debe ser positivo")
    return args


def build_world(cfg: MissionConfig, from_counter: bool, high_desk: bool = False):
    from sim.g1_scene import build_model, reset_to_stand, site_pose
    m = build_model(str(Path(__file__).resolve().parents[1] / "sim" / "office_g1_highdesk.xml")) if high_desk else build_model()
    d = mujoco.MjData(m)
    reset_to_stand(m, d, *site_pose(m, cfg.counter_site if from_counter else cfg.spawn_site))
    return m, d


def camera_window_hook(perception, period=0.3):
    import cv2
    state = {"next": 0.0}

    def hook(d):
        if d.time >= state["next"]:
            res = perception.detect()
            cv2.imshow("Camara del robot (g1/head_cam)", perception.annotated_image(res))
            cv2.waitKey(1)
            state["next"] = d.time + period
    return hook


def print_summary(mission: Mission):
    log.info("\n================ RESUMEN ================")
    for r in mission.records:
        label = ("AVISO" if r.warning else "OK   ") if r.ok else "FALLO"
        log.info(f"{label} {r.state.name:22s} t={r.sim_start:6.1f}s  "
                 f"duró {r.sim_duration:5.1f}s sim / {r.wall_duration:5.1f}s real  {r.message}")
    ran = {r.state for r in mission.records}
    for s in SEQUENCE:
        if s not in ran and mission.final_state == State.FALLIDA:
            log.info(f"  --  {s.name:22s} (no se ejecutó)")
    log.info(f"RESULTADO: {mission.final_state.value.upper()}" + (f" -> {mission.failure}" if mission.failure else ""))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):            # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    args = parse_args(argv)
    cfg = MissionConfig(assisted_alignment=not args.no_assist, stand_mode="anchor" if args.anchor_stand else "balance",
                        gait=GaitConfig(**({"policy_path": args.policy} if args.policy else {})))

    from perception.glass_perception import GlassPerception
    from sim.grasp import RightArmHand

    m, d = build_world(cfg, args.from_counter, args.high_desk)
    gait = GaitPolicy(m, cfg.gait)
    viewer_ctx = nullcontext() if args.headless else mujoco.viewer.launch_passive(m, d)
    with viewer_ctx as viewer:
        if viewer is not None:                        # camera that follows the robot
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = m.body("g1/pelvis").id
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.2, 225, -28
            viewer.sync()
        balance = None
        if cfg.stand_mode == "balance":
            from mission.balance import BalancePolicy
            balance = BalancePolicy(m)
        robot = Robot(m, d, gait, viewer, args.speed, cfg.gait.min_pelvis_height, balance=balance)
        perception = GlassPerception(m, d)
        if args.cam and viewer is not None:
            robot.hooks.append(camera_window_hook(perception))
        arm = RightArmHand(m, d, step_fn=robot.step)
        mission = Mission(robot, arm, perception, cfg, log=log.info)
        start = State.ALINEAR_EN_ENCIMERA if args.from_counter else State.CAMINAR_A_ENCIMERA
        stop = State[args.stop_after] if args.stop_after else None
        try:
            ok = mission.run(start, stop)
        finally:
            print_summary(mission)
        if viewer is not None:
            log.info("Cierra la ventana del visor para terminar.")
            robot.idle_until_viewer_closed()
        perception.renderer.close()
    if args.cam:
        import cv2
        cv2.destroyAllWindows()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
