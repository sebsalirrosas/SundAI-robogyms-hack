"""Regenerates every image of the README (docs/img/) from the simulation. Simulator renders only.

    python docs/make_images.py                      # runs the mission once (no window) and renders everything
    python docs/make_images.py --from-states        # only re-render (after changing a camera below): reuses the
                                                    # simulation states saved by the previous run

Images: oficina.png (overview), route.png (top view + walked path), mission_1..6_*.png (key moments of the
mission) and perception.png (what the head camera sees). Run it again whenever the scene or the mission changes.
"""
import argparse
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from mission.app import build_world  # noqa: E402
from mission.balance import BalancePolicy  # noqa: E402
from mission.config import MissionConfig  # noqa: E402
from mission.runtime import GaitPolicy, Robot  # noqa: E402
from mission.states import Mission, State  # noqa: E402
from perception.glass_perception import GlassPerception  # noqa: E402
from perception.surface import measure_surface  # noqa: E402
from sim.g1_scene import render_head_rgbd  # noqa: E402
from sim.g1_scene import world_to_pixel as world_to_pixel_head  # noqa: E402
from sim.grasp import RightArmHand  # noqa: E402

OUT = ROOT / "docs" / "img"
STATES_FILE = ROOT / "sim" / "renders" / "readme_states.npz"      # sim/renders/ is not versioned
W, H = 1280, 720
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION

# name -> (eye, target) in world coordinates, or a function of the robot's pelvis position
SHOTS = {
    "oficina": ((2.6, -11.2, 9.2), (-5.0, -1.9, 0.2)),
    "detect": ((2.75, 3.05, 1.95), (1.55, 4.35, 0.95)),
    "grasp": ((2.30, 4.02, 1.34), (1.62, 4.52, 1.00)),
    "carry": lambda p: (p + [-1.1, -2.2, 0.55], p + [-0.25, 0.0, 0.12]),
    "measure": ((-4.25, -3.30, 1.95), (-6.60, -4.80, 0.90)),
    "place": ((-7.80, -4.10, 1.45), (-6.82, -4.74, 0.88)),
    "delivered": ((-5.55, -3.55, 2.25), (-6.80, -4.75, 0.90)),
}
CARRY_X = -3.0                    # the "carry" still is taken when the robot crosses this x in the corridor


def free_camera(eye, target):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    f = np.asarray(target, float) - np.asarray(eye, float)
    cam.lookat[:] = target
    cam.distance = float(np.linalg.norm(f))
    cam.azimuth = math.degrees(math.atan2(f[1], f[0]))
    cam.elevation = math.degrees(math.asin(f[2] / np.linalg.norm(f)))
    return cam


def get_state(m, d):
    s = np.empty(mujoco.mj_stateSize(m, SPEC))
    mujoco.mj_getState(m, d, s, SPEC)
    return s


def set_state(m, d, s):
    mujoco.mj_setState(m, d, s, SPEC)
    mujoco.mj_forward(m, d)


def simulate(m, d, robot, perception):
    """Runs the mission and returns the simulation states at the key moments + the walked path."""
    cfg = MissionConfig()
    arm = RightArmHand(m, d, step_fn=robot.step)
    mission = Mission(robot, arm, perception, cfg, log=print)
    states, path, phase = {"start": get_state(m, d)}, [], {"name": "", "samples": []}
    glass_bottom = d.site("water_glass_bottom")

    def hook(d_):
        if not path or d_.time - path[-1][0] >= 0.1:
            path.append((d_.time, *robot.xy))
            if phase["name"] == "place":
                phase["samples"].append((float(glass_bottom.xpos[2]), get_state(m, d_)))
        if phase["name"] == "carry" and "carry" not in states and robot.xy[0] < CARRY_X:
            states["carry"] = get_state(m, d_)
    robot.hooks.append(hook)

    def run(first, last, name=None, phase_name=""):
        phase["name"] = phase_name
        if not mission.run(first, last):
            raise SystemExit(f"the mission failed: {mission.failure}")
        phase["name"] = ""
        if name:
            states[name] = get_state(m, d)

    run(State.CAMINAR_A_ENCIMERA, State.DETECTAR_VASO, "detect")
    run(State.AGARRAR, State.AGARRAR, "grasp")
    run(State.LEVANTAR, State.BRAZO_EN_L)
    run(State.CAMINAR_A_ESCRITORIO, State.CAMINAR_A_ESCRITORIO, phase_name="carry")
    run(State.MEDIR_MESA, State.MEDIR_MESA, "measure")
    run(State.ACERCARSE_AL_ESCRITORIO, State.PARAR_EN_ESCRITORIO)
    run(State.ENTREGAR, State.ENTREGAR, "delivered", phase_name="place")
    lowest = min(z for z, _ in phase["samples"])                     # touchdown: first sample at the lowest height
    states["place"] = next(s for z, s in phase["samples"] if z < lowest + 0.002)
    return states, np.array(path)


def inset(img, small, label):
    """Paste a small image (what the head camera sees) at the bottom right."""
    h, w = small.shape[:2]
    img[H - h - 16:H - 16, W - w - 16:W - 16] = small
    cv2.rectangle(img, (W - w - 17, H - h - 17), (W - 16, H - 16), (255, 255, 255), 2)
    cv2.rectangle(img, (W - w - 17, H - h - 49), (W - 16, H - h - 17), (20, 20, 20), -1)
    cv2.putText(img, label, (W - w - 8, H - h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def depth_colors(depth):
    near, far = np.percentile(depth, [1, 99])                      # red = near, blue = far
    u = np.clip((depth - near) / max(far - near, 1e-6), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((255 * (1 - u)).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def save(name, rgb):
    path = OUT / name
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"  {path.relative_to(ROOT)}  ({path.stat().st_size / 1024:.0f} kB)")


def world_to_pixel(m, d, cam_name, points, w, h):
    cam = d.cam(cam_name)
    pc = (np.asarray(points, float) - cam.xpos) @ cam.xmat.reshape(3, 3)       # camera frame: x right, y up, looks to -z
    f = (h / 2) / math.tan(math.radians(m.cam(cam_name).fovy[0]) / 2)
    return np.stack([w / 2 + f * pc[:, 0] / -pc[:, 2], h / 2 - f * pc[:, 1] / -pc[:, 2]], axis=1)


ROUTE_LABELS = (("1 start", (-130, 40)), ("2 pick-up", (20, -14)), ("3 delivery", (-185, 50)))   # text, pixel offset


def route_image(m, d, states, path, labels=ROUTE_LABELS, font=0.75):
    """Top view of the office with the path the robot actually walked and the three key points."""
    set_state(m, d, states["start"])
    tw, th = 1400, 1120
    rt = mujoco.Renderer(m, th, tw)
    rt.update_scene(d, camera="cam_topdown")
    top = rt.render().copy()
    rt.close()
    pts = world_to_pixel(m, d, "cam_topdown", np.c_[path[:, 1:3], np.full(len(path), 0.05)], tw, th)
    cv2.polylines(top, [np.round(pts).astype(np.int32)], False, (255, 255, 255), 9, cv2.LINE_AA)
    cv2.polylines(top, [np.round(pts).astype(np.int32)], False, (225, 40, 40), 4, cv2.LINE_AA)
    points = (path[0, 1:3], m.site("glass_spawn").pos[:2], m.site("target_glass").pos[:2])
    for xy, (text, offset) in zip(points, labels):
        u, v = world_to_pixel(m, d, "cam_topdown", [[xy[0], xy[1], 0.9]], tw, th)[0]
        org = (int(u + offset[0]), int(v + offset[1]))
        (lw, lh), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, 2)
        cv2.rectangle(top, (org[0] - 8, org[1] - lh - 9), (org[0] + lw + 8, org[1] + 9), (255, 255, 255), -1)
        cv2.rectangle(top, (org[0] - 8, org[1] - lh - 9), (org[0] + lw + 8, org[1] + 9), (40, 40, 40), 1)
        cv2.putText(top, text, org, cv2.FONT_HERSHEY_SIMPLEX, font, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.circle(top, (int(u), int(v)), 9, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(top, (int(u), int(v)), 6, (225, 40, 40), -1, cv2.LINE_AA)
    return top[150:th - 100, 150:tw - 110]                       # crop the city around the floor plate


def render_all(m, d, robot, perception, states, path):
    OUT.mkdir(parents=True, exist_ok=True)
    r = mujoco.Renderer(m, H, W)
    pelvis = m.body("g1/pelvis").id

    def still(state, shot):
        set_state(m, d, states[state])
        eye, target = SHOTS[shot](d.xpos[pelvis].copy()) if callable(SHOTS[shot]) else SHOTS[shot]
        r.update_scene(d, camera=free_camera(eye, target))
        return r.render().copy()

    def head(size=(400, 300)):
        rgb, depth = render_head_rgbd(m, d, perception.renderer, perception.cam)
        return rgb, depth, lambda im: cv2.resize(im, size, interpolation=cv2.INTER_AREA)

    print("images:")
    save("oficina.png", still("start", "oficina"))

    # 1 detect: third-person view + the detection drawn on the head camera image
    img = still("detect", "detect")
    res = perception.detect()
    annotated = cv2.cvtColor(perception.annotated_image(res), cv2.COLOR_BGR2RGB)
    _, depth, small = head()
    save("mission_1_detect.png", inset(img, small(annotated), "head camera + OpenCV detection"))

    pick_row = (annotated, depth_colors(depth))

    save("mission_2_grasp.png", still("grasp", "grasp"))
    save("mission_3_carry.png", still("carry", "carry"))

    img = still("measure", "measure")
    rgb, depth, small = head()
    save("mission_4_measure.png", inset(img, small(depth_colors(depth)), "head camera: depth"))

    # perception figure: what the head camera sees at the pick-up (detection) and at the delivery (desk height)
    target = d.site("target_glass").xpos[:2]
    surf = measure_surface(perception, target)
    ring = [world_to_pixel_head(np.array([target[0] + 0.15 * math.cos(a), target[1] + 0.15 * math.sin(a), surf["z"]]), m, d)[:2]
            for a in np.linspace(0, 2 * math.pi, 49)]
    rgb = rgb.copy()
    cv2.polylines(rgb, [np.round(ring).astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
    for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):          # outlined: the desk is almost white
        cv2.putText(rgb, f"desk height measured here: {surf['z']:.3f} m", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, thick, cv2.LINE_AA)
    gap, top_h = 12, 44
    fig = np.full((2 * (480 + top_h) + gap, 640 * 2 + gap, 3), 255, np.uint8)
    rows = ((pick_row, "Pick-up: the water is segmented by color (RGB)", "Pick-up: depth gives its 3D position and the counter height"),
            ((rgb, depth_colors(depth)), "Delivery: only (x, y) of the destination is known (RGB)", "Delivery: depth gives the desk height (red = near)"))
    for k, ((left, right), text_l, text_r) in enumerate(rows):
        y = k * (480 + top_h + gap)
        fig[y + top_h:y + top_h + 480, :640], fig[y + top_h:y + top_h + 480, 640 + gap:] = left, right
        for x, text in ((8, text_l), (640 + gap + 8, text_r)):
            cv2.putText(fig, text, (x, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 30), 1, cv2.LINE_AA)
    save("perception.png", fig)

    save("mission_5_place.png", still("place", "place"))
    save("mission_6_delivered.png", still("delivered", "delivered"))

    save("route.png", route_image(m, d, states, path))
    r.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-states", action="store_true", help="re-render from the states of the previous run")
    args = ap.parse_args()
    cfg = MissionConfig()
    m, d = build_world(cfg, False, False)
    robot = Robot(m, d, GaitPolicy(m, cfg.gait), None, 1.0, cfg.gait.min_pelvis_height, balance=BalancePolicy(m))
    perception = GlassPerception(m, d)
    if args.from_states:
        data = np.load(STATES_FILE)
        states, path = {k: data[k] for k in data.files if k != "path"}, data["path"]
    else:
        states, path = simulate(m, d, robot, perception)
        STATES_FILE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(STATES_FILE, path=path, **states)
    render_all(m, d, robot, perception, states, path)
    perception.renderer.close()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
