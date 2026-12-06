"""Offscreen renderer for the office scene.

Examples (run from the project root, SundAIHack/):
  .venv/Scripts/python.exe sim/tools/render.py sim/office.xml --cams all
  .venv/Scripts/python.exe sim/tools/render.py sim/office.xml --cams cam_parte1,cam_parte5
  .venv/Scripts/python.exe sim/tools/render.py sim/office.xml --free=1.6,4.5,0.95,1.2,90,-25 --out sim/renders/glass_close.png
  .venv/Scripts/python.exe sim/tools/render.py sim/office.xml --lookfrom=2,-1,1.5 --lookat=1.5,4.5,0.9 --fovy 70
  .venv/Scripts/python.exe sim/tools/render.py sim/office.xml --cams cam_overview --groups 0,1,2,4 --sim 2

NOTE: use the "--opt=value" form when a value starts with a minus sign.

Options:
  --cams      comma-separated camera names, or "all" (every named camera in the model)
  --free      free camera: lookat_x,lookat_y,lookat_z,distance,azimuth,elevation (deg)
  --lookfrom/--lookat  free camera from an eye position toward a target point (prints xyaxes
                       you can paste into a <camera pos=... xyaxes=...> element)
  --groups    geom groups to show (default 0,1,2; add 4 to show ceilings)
  --sim       simulate this many seconds before rendering (default 0)
  --w/--h     image size (default 1600x1200, same 4:3 as the photos)
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from pngio import write_png  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def lookat_xyaxes(eye, target, up=(0, 0, 1)):
    eye = np.asarray(eye, float); target = np.asarray(target, float)
    f = target - eye; f /= np.linalg.norm(f)
    x = np.cross(f, up); x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--cams", default="")
    ap.add_argument("--free", default="")
    ap.add_argument("--lookfrom", default="")
    ap.add_argument("--lookat", default="")
    ap.add_argument("--fovy", type=float, default=None)
    ap.add_argument("--groups", default="0,1,2")
    ap.add_argument("--sim", type=float, default=0.0)
    ap.add_argument("--w", type=int, default=1600)
    ap.add_argument("--h", type=int, default=1200)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.model)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    if args.sim > 0:
        for _ in range(int(args.sim / m.opt.timestep)):
            mujoco.mj_step(m, d)
    print(f"model ok: nbody={m.nbody} ngeom={m.ngeom} nlight={m.nlight} ncam={m.ncam} nq={m.nq}")

    w = min(args.w, m.vis.global_.offwidth); h = min(args.h, m.vis.global_.offheight)
    r = mujoco.Renderer(m, h, w)
    opt = mujoco.MjvOption()
    groups = {int(g) for g in args.groups.split(",") if g != ""}
    for g in range(6):
        opt.geomgroup[g] = 1 if g in groups else 0
        opt.sitegroup[g] = 1 if g in groups else 0

    stem = os.path.splitext(os.path.basename(args.model))[0]
    out_dir = os.path.join(ROOT, "sim", "renders")
    jobs = []  # (label, camera)
    if args.cams:
        names = ([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
                 if args.cams == "all" else args.cams.split(","))
        for n in names:
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n)
            if cid < 0:
                print(f"  !! camera '{n}' not found"); continue
            jobs.append((n, cid))
    if args.free:
        lx, ly, lz, dist, az, el = [float(v) for v in args.free.split(",")]
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (lx, ly, lz); cam.distance = dist; cam.azimuth = az; cam.elevation = el
        jobs.append(("free", cam))
    if args.lookfrom and args.lookat:
        eye = [float(v) for v in args.lookfrom.split(",")]
        tgt = [float(v) for v in args.lookat.split(",")]
        x, y = lookat_xyaxes(eye, tgt)
        print("  xyaxes for <camera>: pos=\"%s\" xyaxes=\"%s\"" % (
            " ".join(f"{v:.3f}" for v in eye), " ".join(f"{v:.3f}" for v in np.r_[x, y])))
        f = np.asarray(tgt) - np.asarray(eye)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = tgt; cam.distance = float(np.linalg.norm(f))
        cam.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        cam.elevation = float(np.degrees(np.arcsin(f[2] / np.linalg.norm(f))))
        jobs.append(("lookfrom", cam))
    if not jobs:
        print("nothing to render: pass --cams, --free or --lookfrom/--lookat"); return

    if args.fovy is not None:
        m.vis.global_.fovy = args.fovy

    for label, cam in jobs:
        r.update_scene(d, camera=cam, scene_option=opt)
        img = r.render()
        if args.out and args.out.lower().endswith(".png") and len(jobs) == 1:
            path = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
        else:
            od = (args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)) if args.out else out_dir
            os.makedirs(od, exist_ok=True)
            path = os.path.join(od, f"{stem}__{label}.png")
        write_png(path, img)
        print("  wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
