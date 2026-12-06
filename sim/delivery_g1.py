"""Demostración integrada de traslado del vaso en MuJoCo."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import math
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perception.glass_perception import GlassPerception
from sim.g1_scene import build_model, reset_to_stand, site_pose
from sim.grasp import (
    HAND_OPEN, RightArmHand, carry_pose_L, detection_from_perception,
    grasp_glass, lift_glass,
)

DEFAULT_POLICY = ROOT.parent / "unitree_rl_gym/deploy/pre_train/g1/motion.pt"
LEG_PARTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
DEFAULT_ANGLES = np.tile([-.1, 0, 0, .3, -.2, 0], 2)
KP = np.tile([100, 100, 100, 150, 40, 40], 2)
KD = np.tile([2, 2, 2, 4, 2, 2], 2)
ZERO = np.zeros(3, dtype=np.float32)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class MissionFailure(RuntimeError):
    pass


class Simulation:
    def __init__(self, model, data, policy_file, viewer, speed):
        self.m, self.d = model, data
        self.viewer, self.speed = viewer, speed
        self.base = data.joint("g1/floating_base_joint")
        names = [f"g1/{side}_{part}_joint" for side in ("left", "right") for part in LEG_PARTS]
        joints = [model.joint(name).id for name in names]
        self.positions = model.jnt_qposadr[joints]
        self.velocities = model.jnt_dofadr[joints]
        self.actuators = np.array([model.actuator(name).id for name in names])
        model.actuator_gainprm[self.actuators, 0] = KP
        model.actuator_biasprm[self.actuators, 1] = -KP
        model.actuator_biasprm[self.actuators, 2] = -KD
        self.policy = torch.jit.load(str(policy_file), map_location="cpu").eval()
        self.previous = np.zeros(12, dtype=np.float32)
        self.command = ZERO.copy()
        self.targets = DEFAULT_ANGLES.copy()
        self.count = 0
        self.last_frame = time.monotonic()
        self.t0 = self.last_frame
        self.anchor = model.equality("g1_base_hold").id
        self.held_leg_pose = data.qpos[self.positions].copy()

    @property
    def xy(self):
        return self.base.qpos[:2].copy()

    @property
    def yaw(self):
        w, x, y, z = self.base.qpos[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y*y + z*z))

    def hold_base(self, ctl, enabled):
        self.command[:] = 0
        self.previous[:] = 0
        self.held_leg_pose = self.d.qpos[self.positions].copy()
        self.targets = self.held_leg_pose.copy()
        ctl.hold_base(enabled)

    def step(self, m, d):
        if self.viewer is not None and not self.viewer.is_running():
            raise MissionFailure("El visor se cerró antes de completar la misión.")
        if d.eq_active[self.anchor]:
            targets = self.held_leg_pose
        else:
            if self.count % 10 == 0:
                w, x, y, z = self.base.qpos[3:7]
                gravity = [2 * (w*y-z*x), -2 * (z*y+w*x), 1-2*(w*w+z*z)]
                phase = 2 * math.pi * (d.time % .8) / .8
                obs = np.concatenate((
                    self.base.qvel[3:6] * .25,
                    gravity,
                    self.command * [2, 2, .25],
                    d.qpos[self.positions] - DEFAULT_ANGLES,
                    d.qvel[self.velocities] * .05,
                    self.previous,
                    [math.sin(phase), math.cos(phase)],
                )).astype(np.float32)
                with torch.inference_mode():
                    self.previous = self.policy(torch.from_numpy(obs[None])).cpu().numpy().reshape(12)
                self.targets = DEFAULT_ANGLES + self.previous * .25
            targets = self.targets

        with self.viewer.lock() if self.viewer is not None else nullcontext():
            d.ctrl[self.actuators] = targets
            mujoco.mj_step(m, d)
        self.count += 1
        if not np.isfinite(self.base.qpos).all() or self.base.qpos[2] < .48:
            raise MissionFailure("El G1 perdió el equilibrio.")
        if self.viewer is not None:
            if time.monotonic() - self.last_frame >= 1 / 30:
                self.viewer.sync()
                self.last_frame = time.monotonic()
            delay = self.t0 + d.time / self.speed - time.monotonic()
            if delay > 0:
                time.sleep(delay)

    def dock(self, ctl, xy, heading):
        """En simulación, alinear la pelvis anclada antes de usar el brazo."""
        self.hold_base(ctl, True)
        anchor = self.m.body("g1_base_anchor").mocapid[0]
        p0 = self.d.mocap_pos[anchor].copy()
        q0 = self.d.mocap_quat[anchor].copy()
        p1 = np.array([*xy, .79])
        a = math.radians(heading) / 2
        q1 = np.array([math.cos(a), 0, 0, math.sin(a)])
        if q0 @ q1 < 0:
            q1 = -q1
        for t in np.linspace(0.0, 1.0, 24):
            u = t*t*(3-2*t)
            self.d.mocap_pos[anchor] = (1-u)*p0 + u*p1
            quat = (1-u)*q0 + u*q1
            self.d.mocap_quat[anchor] = quat / np.linalg.norm(quat)
            ctl.hold(.02)
        ctl.hold(.25)

    def walk_to(self, name, xy, *, heading=None, tolerance=.10, carrying=None,
                backward=False, vmax=.26):
        goal = np.asarray(xy)
        self.command[:] = 0
        target_heading = None if heading is None else math.radians(heading)
        deadline = self.d.time + 8 + np.linalg.norm(goal - self.xy) / .085
        still_since = None
        next_report = self.d.time
        print(f"[caminar] {name} → {goal.round(3)}", flush=True)

        while self.d.time < deadline:
            dx, dy = goal - self.xy
            distance = math.hypot(dx, dy)
            aimed = target_heading is None or abs(wrap(target_heading - self.yaw)) <= math.radians(11)
            if distance <= tolerance and aimed:
                if heading is None and not backward:
                    return
                self.command[:] = 0
                if still_since is None:
                    still_since = self.d.time
                elif self.d.time - still_since >= .10:
                    return
            else:
                still_since = None
                direction = math.atan2(dy, dx)
                if backward:
                    desired = target_heading
                elif distance <= .27 and target_heading is not None:
                    desired = target_heading
                else:
                    desired = direction
                error = wrap(desired - self.yaw)
                turn = np.clip(1.15 * error, -.38, .38)
                if abs(error) < math.radians(28) and distance > tolerance:
                    magnitude = np.clip(.9 * distance, .11, vmax)
                    delta = wrap(direction - self.yaw)
                    vx = magnitude * math.cos(delta)
                    vy = np.clip(magnitude * math.sin(delta), -.09, .09)
                else:
                    vx, vy = 0, 0
                self.command[:] = [vx, vy, turn]

            self.step(self.m, self.d)
            if self.d.time >= next_report:
                print(f"  t={self.d.time:.1f}s xy={self.xy.round(2)} d={distance:.2f}"
                      f" yaw={math.degrees(self.yaw):.0f} cmd={self.command.round(2)}", flush=True)
                next_report += 2
                if carrying is not None:
                    offset = np.linalg.norm(carrying.glass_in_site() - self.grip_offset)
                    if offset > .06 or carrying.glass_tilt_deg() > 25:
                        raise MissionFailure("El vaso se desplazó demasiado o perdió la vertical.")

        raise MissionFailure(f"No se alcanzó {name}; error final {np.linalg.norm(goal-self.xy):.2f} m.")

    def finish(self):
        if self.viewer is not None:
            print("Cierra el visor para terminar.", flush=True)
            while self.viewer.is_running():
                time.sleep(.05)


def check(report):
    print(report, flush=True)
    if not report.ok:
        raise MissionFailure(f"Falló la fase {report.phase}. Revisa el reporte anterior.")


def place_glass(ctl):
    """Depósito en un site conocido, usando pose del vaso del simulador."""
    d = ctl.d
    target = d.site("target_glass").xpos.copy()
    bottom = d.site("water_glass_bottom").xpos.copy()
    grasp, rotation = ctl.site_pose()
    goal = grasp + target - bottom
    goal[2] += .025
    above = goal + np.array([0, 0, .10])
    for label, point in (("elevar", grasp + [0, 0, .10]),
                         ("situar sobre el escritorio", above), ("bajar", goal)):
        error, _, tracking, contacts = ctl.move(point, rotation, duration=1.6)
        if error > .01 or tracking > .03 or contacts:
            raise MissionFailure(f"No se pudo {label}: IK={error:.3f} m, error={tracking:.3f} m, contactos={contacts}.")
    ctl.move_hand(HAND_OPEN, duration=.7, settle=.5)
    ctl.hold(.5)
    bottom = d.site("water_glass_bottom").xpos
    error_xy = np.linalg.norm(bottom[:2] - target[:2])
    if error_xy > .08 or abs(bottom[2] - target[2]) > .035 or ctl.glass_tilt_deg() > 15:
        raise MissionFailure(f"El vaso no quedó estable en el destino: error lateral {error_xy:.3f} m.")
    print(f"[entrega] Vaso sobre el escritorio; error lateral {error_xy:.3f} m.", flush=True)


def run_mission(sim, *, from_counter, pick_only):
    m, d = sim.m, sim.d
    counter, counter_yaw = site_pose(m, "stop_counter")
    if not from_counter:
        sim.walk_to("paso previo de la cocina", (1.50, 3.60), tolerance=.20)
        sim.walk_to("stop_counter", counter, heading=counter_yaw, tolerance=.055)

    ctl = RightArmHand(m, d, step_fn=sim.step)
    sim.dock(ctl, counter, counter_yaw)
    perc = GlassPerception(m, d)
    try:
        ctl.hold(.35)
        result = perc.detect()
        print(f"[detección] found={result['found']} upright={result['upright']} "
              f"center_world={result['center_world']}", flush=True)
        check(grasp_glass(ctl, detection_from_perception(result), perc))
        check(lift_glass(ctl, perc=perc))
        if pick_only:
            return

        sim.grip_offset = ctl.glass_in_site().copy()
        sim.hold_base(ctl, False)
        back, back_yaw = site_pose(m, "stop_counter_back")
        back = (back[0], back[1] - .10)  # margen para plegar el brazo
        sim.walk_to("stop_counter_back", back, heading=back_yaw, backward=True,
                    tolerance=.045, carrying=ctl, vmax=.17)
        sim.hold_base(ctl, True)
        check(carry_pose_L(ctl))
        sim.grip_offset = ctl.glass_in_site().copy()
        sim.hold_base(ctl, False)

        # Ruta por el pasillo al oeste de la barra y acceso al escritorio desde el este.
        for name, xy in (("pasillo cocina", (.65, 3.65)),
                         ("salida de cocina", (.65, -.75)),
                         ("pasillo sur", (-4.8, -2.0)),
                         ("este del escritorio", (-5.7, -4.8))):
            sim.walk_to(name, xy, tolerance=.22, carrying=ctl, vmax=.24)
        desk, desk_yaw = site_pose(m, "stop_desk")
        sim.walk_to("stop_desk", desk, heading=desk_yaw, tolerance=.085,
                    carrying=ctl, vmax=.18)
        sim.dock(ctl, desk, desk_yaw)
        place_glass(ctl)
    finally:
        perc.renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--from-counter", action="store_true", help="Iniciar en la parada del vaso.")
    parser.add_argument("--pick-only", action="store_true", help="Terminar después de levantar el vaso.")
    parser.add_argument("--headless", action="store_true", help="Ejecutar sin visor interactivo.")
    parser.add_argument("--speed", type=float, default=1.0, help="Factor de reproducción del visor.")
    args = parser.parse_args()
    if not args.policy.is_file():
        parser.error(f"no se encuentra {args.policy}. Indica --policy con la ruta a motion.pt.")
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed debe ser positivo")

    m = build_model()
    m.opt.timestep = .002
    d = mujoco.MjData(m)
    if args.from_counter:
        reset_to_stand(m, d, *site_pose(m, "stop_counter"))
    else:
        reset_to_stand(m, d, *site_pose(m, "robot_spawn"))
    torch.set_num_threads(1)
    context = nullcontext() if args.headless else mujoco.viewer.launch_passive(m, d)
    with context as viewer:
        if viewer is not None:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = m.camera("cam_topdown").id
            viewer.sync()
        sim = Simulation(m, d, args.policy, viewer, args.speed)
        try:
            run_mission(sim, from_counter=args.from_counter, pick_only=args.pick_only)
        except MissionFailure as exc:
            print(f"[misión detenida] {exc}", file=sys.stderr, flush=True)
            sim.finish()
            return 1
        sim.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
