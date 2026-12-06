"""Records the full mission to a video (no window): docs/media/mission.mp4 (H.264) + docs/media/mission.gif.

    python -m mission.record                 # default mission (assisted stops + Balance standing)
    python -m mission.record --no-assist     # any option of `python -m mission` is accepted

Chase camera that follows the robot, the current state on top, and the robot's head camera as an inset.
Needs the optional tools in requirements.txt (imageio-ffmpeg for the MP4, Pillow for the GIF).
"""
import math
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

from mission.app import build_world, parse_args
from mission.config import GaitConfig, MissionConfig
from mission.runtime import GaitPolicy, Robot
from mission.states import SEQUENCE, Mission, State

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "media"
W, H = 1280, 720
FPS_SIM = 15                      # frames per simulated second
SPEEDUP = 2                       # MP4 plays at 2x (30 fps)
GIF_EVERY, GIF_W, GIF_FPS = 8, 400, 10   # GIF: every 8th frame (0.53 s sim) at 10 fps -> ~5x

LABELS = {
    "CAMINAR_A_ENCIMERA": "Walk to the kitchen counter", "ALINEAR_EN_ENCIMERA": "Stop and stand still (Balance policy)",
    "DETECTAR_VASO": "Detect the glass (camera + OpenCV)", "AGARRAR": "Grasp the glass", "LEVANTAR": "Lift it",
    "RETROCEDER": "Step back", "BRAZO_EN_L": "Fold the arm (L carry pose)", "CAMINAR_A_ESCRITORIO": "Walk to the desk",
    "MEDIR_MESA": "Measure the desk height (camera)", "ACERCARSE_AL_ESCRITORIO": "Approach the desk",
    "ALINEAR_EN_ESCRITORIO": "Stop and stand still (Balance policy)", "ENTREGAR": "Place the glass on the desk",
}


class Recorder:
    def __init__(self, m, d, robot, perception):
        self.m, self.d, self.robot, self.perc = m, d, robot, perception
        self.r = mujoco.Renderer(m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation = 2.6, -20
        self.az = None
        self.next_t = 0.0
        self.n_frames = 0
        self.gif_frames = []           # only every GIF_EVERY-th frame, already downscaled
        self.writer = None             # imageio-ffmpeg generator (H.264): frames are streamed, not kept in memory
        self.state, self.state_name = "", ""
        self.pelvis = m.body("g1/pelvis").id

    # "director": fixed shots where the arm works, a chase camera while walking
    SHOTS = {"kitchen": ((2.75, 3.05, 1.95), (1.55, 4.35, 0.95)),          # eye, target (world)
             "desk": ((-5.55, -3.55, 2.25), (-6.80, -4.75, 0.90))}
    STATE_SHOT = {"CAMINAR_A_ENCIMERA": "kitchen", "ALINEAR_EN_ENCIMERA": "kitchen", "DETECTAR_VASO": "kitchen", "AGARRAR": "kitchen",
                  "LEVANTAR": "kitchen", "RETROCEDER": "kitchen", "BRAZO_EN_L": "kitchen",
                  "CAMINAR_A_ESCRITORIO": "chase_high", "MEDIR_MESA": "chase", "ACERCARSE_AL_ESCRITORIO": "desk", "ALINEAR_EN_ESCRITORIO": "desk",
                  "ENTREGAR": "desk"}

    def _aim(self, eye, target):
        f = np.asarray(target, float) - np.asarray(eye, float)
        self.cam.lookat[:] = target
        self.cam.distance = float(np.linalg.norm(f))
        self.cam.azimuth = math.degrees(math.atan2(f[1], f[0]))
        self.cam.elevation = math.degrees(math.asin(f[2] / np.linalg.norm(f)))

    def __call__(self, d):
        if d.time < self.next_t:
            return
        self.next_t += 1.0 / FPS_SIM
        shot = self.STATE_SHOT.get(self.state_name, "chase")
        if shot == "chase_high":       # follows the robot from the open floor to the south-east, looking north-west:
            self.az = None             # the kitchen / meeting-room walls stay behind the robot, never in front
            self.cam.azimuth, self.cam.distance, self.cam.elevation = 150.0, 4.8, -38
            self.cam.lookat[:] = d.xpos[self.pelvis] + [0, 0, 0.2]
        elif shot == "chase":          # behind the robot, a bit to the right; smoothed so turns are not jerky
            target = math.degrees(self.robot.yaw) + 25
            if self.az is None:
                self.az = target
            self.az += 0.06 * ((target - self.az + 180) % 360 - 180)
            self.cam.azimuth, self.cam.distance, self.cam.elevation = self.az, 3.0, -24
            self.cam.lookat[:] = d.xpos[self.pelvis] + [0, 0, 0.2]
        else:
            self.az = None
            self._aim(*self.SHOTS[shot])
        self.r.update_scene(d, camera=self.cam)
        img = self.r.render().copy()
        # inset: what the robot sees
        head = self._head_view()
        h, w = head.shape[:2]
        img[H - h - 16:H - 16, W - w - 16:W - 16] = head
        cv2.rectangle(img, (W - w - 17, H - h - 17), (W - 16, H - 16), (255, 255, 255), 2)
        cv2.putText(img, "robot head camera", (W - w - 12, H - h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        # banner with the current state
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (W, 64), (20, 20, 20), -1)
        img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
        cv2.putText(img, self.state, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"t = {d.time:5.1f} s", (W - 190, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2,
                    cv2.LINE_AA)
        if self.writer is not None:
            self.writer.send(np.ascontiguousarray(img))
        if self.n_frames % GIF_EVERY == 0:
            self.gif_frames.append(cv2.resize(img, (GIF_W, int(GIF_W * H / W)), interpolation=cv2.INTER_AREA))
        self.n_frames += 1

    def _head_view(self):
        from sim.g1_scene import render_head_rgbd
        rgb, _ = render_head_rgbd(self.m, self.d, self.perc.renderer, self.perc.cam)
        return cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)

    def set_state(self, i, n, state):
        self.state_name = state.name
        self.state = f"{i}/{n}  {LABELS.get(state.name, state.name)}"


def main(argv=None):
    args = parse_args(argv)
    cfg = MissionConfig(assisted_alignment=not args.no_assist, stand_mode="anchor" if args.anchor_stand else "balance",
                        gait=GaitConfig(**({"policy_path": args.policy} if args.policy else {})))
    from perception.glass_perception import GlassPerception
    from sim.grasp import RightArmHand

    m, d = build_world(cfg, args.from_counter, args.high_desk)
    gait = GaitPolicy(m, cfg.gait)
    balance = None
    if cfg.stand_mode == "balance":
        from mission.balance import BalancePolicy
        balance = BalancePolicy(m)
    robot = Robot(m, d, gait, None, 1.0, cfg.gait.min_pelvis_height, balance=balance)
    perception = GlassPerception(m, d)
    rec = Recorder(m, d, robot, perception)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import imageio_ffmpeg
    mp4 = OUT_DIR / "mission.mp4"
    rec.writer = imageio_ffmpeg.write_frames(str(mp4), (W, H), fps=FPS_SIM * SPEEDUP, codec="libx264",
                                             quality=5, macro_block_size=8, pix_fmt_out="yuv420p")
    rec.writer.send(None)
    robot.hooks.append(rec)
    arm = RightArmHand(m, d, step_fn=robot.step)
    mission = Mission(robot, arm, perception, cfg, log=print)

    states = SEQUENCE[SEQUENCE.index(State.ALINEAR_EN_ENCIMERA if args.from_counter else State.CAMINAR_A_ENCIMERA):]
    orig = robot.set_overlay

    def set_overlay(state=None, detail=None, result=None):      # mirror the state banner into the video
        if state and "/" in state.split()[0]:
            i, n = map(int, state.split()[0].split("/"))
            rec.set_state(i, n, states[i - 1])
        orig(state, detail, result)
    robot.set_overlay = set_overlay

    ok = mission.run(states[0], State[args.stop_after] if args.stop_after else None)
    if mission.final_state == State.COMPLETADA:
        rec.state = "MISSION COMPLETE: the glass is on the desk"
    else:
        rec.state = f"STOPPED after {mission.records[-1].state.name}" if ok else f"FAILED: {mission.failure}"
    for _ in range(FPS_SIM * 2):                                 # 2 s of final pose
        robot.wait(1.0 / FPS_SIM)

    rec.writer.close()
    from PIL import Image
    pal = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=96) for f in rec.gif_frames]
    gif = OUT_DIR / "mission.gif"
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=int(1000 / GIF_FPS), loop=0, optimize=True)
    print(f"\nvideo: {mp4} ({mp4.stat().st_size / 1e6:.1f} MB, {rec.n_frames / (FPS_SIM * SPEEDUP):.0f} s)"
          f"\ngif:   {gif} ({gif.stat().st_size / 1e6:.1f} MB, {len(pal) / GIF_FPS:.0f} s)")
    perception.renderer.close()
    return 0 if ok else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
