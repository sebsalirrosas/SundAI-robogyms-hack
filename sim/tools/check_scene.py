"""Sanity check: compiles the scene, simulates a few seconds and verifies the glass rests stably.

Run:  python sim/tools/check_scene.py [sim/office.xml]
"""
import sys
import time

import mujoco
import numpy as np

import os
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "office.xml")
m = mujoco.MjModel.from_xml_path(path)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "water_glass")
top = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "water_glass_top")
tgt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "target_glass")
p0 = d.xpos[gid].copy()

print(f"model: nbody={m.nbody} ngeom={m.ngeom} nq={m.nq} nv={m.nv} timestep={m.opt.timestep}")
print(f"glass start {np.round(p0, 4)}   target {np.round(d.site_xpos[tgt], 4)}   "
      f"straight-line distance {np.linalg.norm(d.site_xpos[tgt][:2] - p0[:2]):.2f} m")
print("initial contacts:")
for c in d.contact[:d.ncon]:
    n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
    n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
    print(f"  {n1} <-> {n2}  dist={c.dist * 1000:.2f} mm")

T = 3.0
t0 = time.perf_counter()
for _ in range(int(T / m.opt.timestep)):
    mujoco.mj_step(m, d)
wall = time.perf_counter() - t0

p1 = d.xpos[gid]
z_axis = d.xmat[gid].reshape(3, 3)[:, 2]
tilt = np.degrees(np.arccos(np.clip(z_axis[2], -1, 1)))
drift = np.linalg.norm(p1 - p0) * 1000
speed = np.linalg.norm(d.cvel[gid])
print(f"after {T}s: drift={drift:.3f} mm  tilt={tilt:.3f} deg  |vel|={speed:.2e}  ncon={d.ncon}  "
      f"realtime factor={T / wall:.0f}x")
ok = drift < 1.0 and tilt < 0.5
print("RESULT:", "OK - glass is stable" if ok else "FAIL - glass moved")
sys.exit(0 if ok else 1)
