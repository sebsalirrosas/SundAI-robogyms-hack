"""Records the full mission to a video (no window): docs/media/mission.mp4 (H.264 + sound) + docs/media/mission.gif.

    python -m mission.record                 # any option of `python -m mission` is accepted (e.g. --high-desk)

The video opens with a short shot of the destination desk while a voice asks for the drink ("¡Peter, mi coñac!",
docs/media/intro_voice.wav); then a "director" camera follows the robot, with the current state on top and the
robot's head camera as an inset. Delete or replace intro_voice.wav to drop or change the intro.
Needs the optional tools in requirements.txt (imageio-ffmpeg for the MP4, Pillow for the GIF and the caption).
"""
import math
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import mujoco
import numpy as np

from mission.app import build_world, parse_args
from mission.balance import BalancePolicy
from mission.config import GaitConfig, MissionConfig
from mission.runtime import GaitPolicy, Robot
from mission.states import SEQUENCE, Mission, State

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "media"
W, H = 1280, 720
FPS_SIM = 15                      # frames per simulated second
SPEEDUP = 2                       # MP4 plays at 2x (30 fps)
FPS = FPS_SIM * SPEEDUP
GIF_EVERY, GIF_W, GIF_FPS = 8, 400, 10   # GIF: every 8th frame (0.53 s sim) at 10 fps -> ~5x

# Intro: generated once with the Windows text-to-speech voice "Microsoft Sabina" (es-MX), trimmed and normalized.
INTRO_VOICE = OUT_DIR / "intro_voice.wav"
INTRO_TITLE = "A Unitree G1 brings a glass of water across the office"
INTRO_CAPTION = "«¡Peter, mi coñac!»"
INTRO_LEAD, INTRO_TAIL = 0.6, 1.0        # [s] of video before / after the voice
INTRO_SHOT = ((-4.60, -2.70, 2.85), (-5.30, -3.35, 2.40), (-6.80, -4.75, 0.90))   # eye from, eye to, target

LABELS = {
    "CAMINAR_A_ENCIMERA": "Walk to the kitchen counter", "PARAR_EN_ENCIMERA": "Stop and stand still (Balance policy)",
    "DETECTAR_VASO": "Detect the glass (camera + OpenCV)", "AGARRAR": "Grasp the glass", "LEVANTAR": "Lift it",
    "RETROCEDER": "Step back", "BRAZO_EN_L": "Fold the arm (L carry pose)", "CAMINAR_A_ESCRITORIO": "Walk to the desk",
    "MEDIR_MESA": "Measure the desk height (camera)", "ACERCARSE_AL_ESCRITORIO": "Approach the desk",
    "PARAR_EN_ESCRITORIO": "Stop and stand still (Balance policy)", "ENTREGAR": "Place the glass on the desk",
}


def _font(size):
    from PIL import ImageFont
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def subtitle(img, text, size=46):
    """Centered subtitle near the bottom (Pillow: OpenCV's built-in fonts have no ñ / ¡)."""
    from PIL import Image, ImageDraw
    pil = Image.fromarray(img).convert("RGBA")
    layer = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = _font(size)
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    tw, th = x1 - x0, y1 - y0
    cx, cy, pad = W // 2, H - 110, 22
    draw.rounded_rectangle((cx - tw // 2 - pad, cy - th // 2 - pad, cx + tw // 2 + pad, cy + th // 2 + pad),
                           radius=16, fill=(15, 15, 15, 185))
    draw.text((cx - tw // 2 - x0, cy - th // 2 - y0), text, font=font, fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(pil, layer).convert("RGB"))


def banner(img, text, right=None):
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (W, 64), (20, 20, 20), -1)
    img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
    cv2.putText(img, text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    if right:
        cv2.putText(img, right, (W - 190, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2, cv2.LINE_AA)
    return img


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
        self.gif_frames = []           # a subset of the frames, already downscaled
        self.writer = None             # imageio-ffmpeg generator (H.264): frames are streamed, not kept in memory
        self.state, self.state_name = "", ""
        self.pelvis = m.body("g1/pelvis").id

    # "director": fixed shots where the arm works, a chase camera while walking
    SHOTS = {"kitchen": ((2.75, 3.05, 1.95), (1.55, 4.35, 0.95)),          # eye, target (world)
             "desk": ((-5.55, -3.55, 2.25), (-6.80, -4.75, 0.90))}
    STATE_SHOT = {"CAMINAR_A_ENCIMERA": "kitchen", "PARAR_EN_ENCIMERA": "kitchen", "DETECTAR_VASO": "kitchen", "AGARRAR": "kitchen",
                  "LEVANTAR": "kitchen", "RETROCEDER": "kitchen", "BRAZO_EN_L": "kitchen",
                  "CAMINAR_A_ESCRITORIO": "chase_high", "MEDIR_MESA": "chase", "ACERCARSE_AL_ESCRITORIO": "desk", "PARAR_EN_ESCRITORIO": "desk",
                  "ENTREGAR": "desk"}

    def _aim(self, eye, target):
        f = np.asarray(target, float) - np.asarray(eye, float)
        self.cam.lookat[:] = target
        self.cam.distance = float(np.linalg.norm(f))
        self.cam.azimuth = math.degrees(math.atan2(f[1], f[0]))
        self.cam.elevation = math.degrees(math.asin(f[2] / np.linalg.norm(f)))

    def _emit(self, img, gif):
        if self.writer is not None:
            self.writer.send(np.ascontiguousarray(img))
        if gif:
            self.gif_frames.append(cv2.resize(img, (GIF_W, int(GIF_W * H / W)), interpolation=cv2.INTER_AREA))
        self.n_frames += 1

    def intro(self, voice_seconds):
        """Opening shot (no simulated time passes): the desk where the glass must arrive, slowly pushing in,
        while somebody there asks for the drink. Returns the intro length in seconds of video."""
        n = int(round((INTRO_LEAD + voice_seconds + INTRO_TAIL) * FPS))
        eye0, eye1, target = (np.array(v, float) for v in INTRO_SHOT)
        for k in range(n):
            u = k / max(1, n - 1)
            self._aim((1 - u) * eye0 + u * eye1, target)
            self.r.update_scene(self.d, camera=self.cam)
            img = banner(self.r.render().copy(), INTRO_TITLE)
            if k >= (INTRO_LEAD - 0.1) * FPS:
                img = subtitle(img, INTRO_CAPTION)
            self._emit(img, gif=k % 3 == 0)            # the GIF plays the intro in real time
        return n / FPS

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
        img = banner(img, self.state, f"t = {d.time:5.1f} s")       # current state
        self._emit(img, gif=self.n_frames % GIF_EVERY == 0)

    def _head_view(self):
        from sim.g1_scene import render_head_rgbd
        rgb, _ = render_head_rgbd(self.m, self.d, self.perc.renderer, self.perc.cam)
        return cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)

    def set_state(self, i, n, state):
        self.state_name = state.name
        self.state = f"{i}/{n}  {LABELS.get(state.name, state.name)}"


def add_voice(silent, voice, out, delay, total):
    """Mux the intro voice into the video: starts `delay` s in, then silence up to the video length `total`."""
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(silent), "-i", str(voice),
           "-filter_complex", f"[1:a]adelay={int(delay * 1000)}:all=1,apad=whole_dur={total:.3f}[a]",
           "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "64k",
           "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)


def main(argv=None):
    args = parse_args(argv)
    cfg = MissionConfig(gait=GaitConfig(**({"policy_path": args.policy} if args.policy else {})))
    from perception.glass_perception import GlassPerception
    from sim.grasp import RightArmHand

    m, d = build_world(cfg, args.from_counter, args.high_desk)
    gait = GaitPolicy(m, cfg.gait)
    robot = Robot(m, d, gait, None, 1.0, cfg.gait.min_pelvis_height, balance=BalancePolicy(m))
    perception = GlassPerception(m, d)
    rec = Recorder(m, d, robot, perception)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import imageio_ffmpeg
    mp4 = OUT_DIR / "mission.mp4"
    has_voice = INTRO_VOICE.exists()
    silent = OUT_DIR / "mission_silent.mp4" if has_voice else mp4
    rec.writer = imageio_ffmpeg.write_frames(str(silent), (W, H), fps=FPS, codec="libx264",
                                             quality=5, macro_block_size=8, pix_fmt_out="yuv420p")
    rec.writer.send(None)
    if has_voice:
        with wave.open(str(INTRO_VOICE)) as wav:
            rec.intro(wav.getnframes() / wav.getframerate())
    robot.hooks.append(rec)
    arm = RightArmHand(m, d, step_fn=robot.step)
    mission = Mission(robot, arm, perception, cfg, log=print)

    states = SEQUENCE[SEQUENCE.index(State.PARAR_EN_ENCIMERA if args.from_counter else State.CAMINAR_A_ENCIMERA):]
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
    seconds = rec.n_frames / FPS
    if has_voice:
        add_voice(silent, INTRO_VOICE, mp4, INTRO_LEAD, seconds)
        silent.unlink()
    from PIL import Image
    pal = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=96) for f in rec.gif_frames]
    gif = OUT_DIR / "mission.gif"
    pal[0].save(gif, save_all=True, append_images=pal[1:], duration=int(1000 / GIF_FPS), loop=0, optimize=True)
    print(f"\nvideo: {mp4} ({mp4.stat().st_size / 1e6:.1f} MB, {seconds:.0f} s{', with the intro voice' if has_voice else ''})"
          f"\ngif:   {gif} ({gif.stat().st_size / 1e6:.1f} MB, {len(pal) / GIF_FPS:.0f} s)")
    perception.renderer.close()
    return 0 if ok else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
