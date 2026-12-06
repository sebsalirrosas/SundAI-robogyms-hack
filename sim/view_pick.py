"""Watch the pick sequence in the MuJoCo viewer.

    python sim/view_pick.py [--speed 1.0] [--cam] [--start-paused]

The robot starts at stop_counter (in front of the glass), detects the glass with the head camera
(perception/), grasps it, verifies the grasp, lifts it, verifies again, is DRAGGED back to
stop_counter_back (stand-in for the walking policy: the base is welded to a moving anchor and the feet
slide) and folds the arm into the 90-degree "L" carry posture. Reports are printed in the console.
When the sequence ends the robot keeps the pose until you close the window.

    --speed         playback speed (1.0 = real time)
    --cam           also show the head-camera image with the detection (OpenCV window)
    --start-paused  wait 3 s before starting (time to place the viewer camera)
Yellow bars on the floor: stop_counter / stop_counter_back. Toggle markers with geom/site group 2.
"""
import argparse
import os
import sys
import time

import mujoco
import mujoco.viewer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from sim.g1_scene import build_model, reset_to_stand, site_pose  # noqa: E402
from sim.grasp import RightArmHand, run_pick_sequence  # noqa: E402
from perception.glass_perception import GlassPerception  # noqa: E402


class ViewerStepper:
    """step_fn for RightArmHand: physics step + real-time pacing + viewer sync (+ optional camera window)."""

    def __init__(self, viewer, speed=1.0, perc=None, cam_every=0.25):
        self.v, self.speed, self.perc, self.cam_every = viewer, speed, perc, cam_every
        self.t0_wall, self.t0_sim, self.next_cam = None, None, 0.0

    def __call__(self, m, d):
        if not self.v.is_running():
            raise SystemExit("viewer closed")
        with self.v.lock():
            mujoco.mj_step(m, d)
        if self.t0_wall is None:
            self.t0_wall, self.t0_sim = time.time(), d.time
        if int(round(d.time / m.opt.timestep)) % 8 == 0:          # ~60 Hz display
            lag = (d.time - self.t0_sim) / self.speed - (time.time() - self.t0_wall)
            if lag > 0:
                time.sleep(lag)
            self.v.sync()
        if self.perc is not None and d.time >= self.next_cam:
            import cv2
            res = self.perc.detect()
            cv2.imshow("Camara del robot (head_cam)", self.perc.annotated_image(res))
            cv2.waitKey(1)
            self.next_cam = d.time + self.cam_every


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--cam", action="store_true")
    ap.add_argument("--start-paused", action="store_true")
    args = ap.parse_args()

    m = build_model()
    d = mujoco.MjData(m)
    reset_to_stand(m, d, *site_pose(m, "stop_counter"))
    perc = GlassPerception(m, d)

    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = [1.55, 4.15, 0.95]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.4, 135, -18
        v.sync()
        if args.start_paused:
            time.sleep(3.0)
        stepper = ViewerStepper(v, args.speed, perc if args.cam else None)
        ctl = RightArmHand(m, d, step_fn=stepper)
        ctl.hold_base(True)            # no walking/balance policy yet: the base is held by a weld
        try:
            ctl.hold(0.5)
            reports = run_pick_sequence(m, d, ctl, perc)
            ok = len(reports) == 4 and all(r.ok for r in reports)
            print("\nRESULTADO:", "secuencia completa OK" if ok else "la secuencia se detuvo (ver arriba)")
            print("Cierra la ventana para terminar.")
            while v.is_running():
                ctl.hold(0.5)           # keep holding the final pose
        except SystemExit:
            pass
    if args.cam:
        import cv2
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
