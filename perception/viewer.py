"""Visor 3D en vivo: el robot de pie en su marca, la oficina y la detección del vaso.

    python perception/viewer.py

- Ventana 3D (MuJoCo): esfera ROJA = centro detectado, cilindro VERDE = vaso estimado (radio y alto).
- Ventana "Camara del robot" (OpenCV): lo que ve la cabeza del robot, con el recuadro.
- Mover el vaso: doble clic sobre el vaso para seleccionarlo y luego Ctrl + clic derecho y arrastrar.
- Cerrar: cierra la ventana 3D (o pulsa Esc en la ventana de la cámara).
El robot no tiene controlador: aquí se le mantiene quieto en la pose "stand" (solo para visualizar).
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # raíz del repo

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from sim.g1_scene import build_model, reset_to_stand, site_pose
from perception.glass_perception import GlassPerception

DETECT_EVERY = 0.2    # segundos entre detecciones


def robot_qpos_indices(m):
    """Índices de qpos/qvel de las articulaciones del robot (prefijo g1/)."""
    qi, vi = [], []
    for j in range(m.njnt):
        if not m.joint(j).name.startswith("g1/"):
            continue
        n_q = {0: 7, 1: 4}.get(m.jnt_type[j], 1)
        n_v = {0: 6, 1: 3}.get(m.jnt_type[j], 1)
        qi += range(m.jnt_qposadr[j], m.jnt_qposadr[j] + n_q)
        vi += range(m.jnt_dofadr[j], m.jnt_dofadr[j] + n_v)
    return np.array(qi), np.array(vi)


def draw_markers(scn, res):
    """Dibuja en la vista 3D el centro detectado y el cilindro estimado."""
    scn.ngeom = 0
    if not res or not res["found"]:
        return
    c = np.array(res["center_world"])
    eye = np.eye(3).ravel()
    mujoco.mjv_initGeom(scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], c, eye,
                        np.array([1, 0, 0, 1], np.float32))
    color = [0, 1, 0, 0.35] if res["upright"] else [1, 0.5, 0, 0.35]
    mujoco.mjv_initGeom(scn.geoms[1], mujoco.mjtGeom.mjGEOM_CYLINDER,
                        [res["radius"] + 0.004, res["height"] / 2 + 0.004, 0], c, eye,
                        np.array(color, np.float32))
    scn.ngeom = 2


def main(headless_steps=None):
    m = build_model()
    d = mujoco.MjData(m)
    reset_to_stand(m, d, *site_pose(m, "stop_counter"))
    qi, vi = robot_qpos_indices(m)
    q_stand = d.qpos[qi].copy()
    perc = GlassPerception(m, d)

    def step():
        mujoco.mj_step(m, d)
        d.qpos[qi] = q_stand          # mantiene al robot quieto (sin controlador)
        d.qvel[vi] = 0
        mujoco.mj_forward(m, d)

    if headless_steps:                # modo prueba sin ventanas
        for _ in range(headless_steps):
            step()
        res = perc.detect()
        print("found", res["found"], "center_world", res["center_world"], "upright", res["upright"])
        return

    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = [1.55, 4.35, 1.0]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.2, -120, -25
        last = 0.0
        res = None
        while v.is_running():
            t0 = time.time()
            with v.lock():
                step()
                if time.time() - last > DETECT_EVERY:
                    res = perc.detect()
                    last = time.time()
                    img = perc.annotated_image(res)
                draw_markers(v.user_scn, res)
            v.sync()
            if res is not None:
                cv2.imshow("Camara del robot", img)
                if cv2.waitKey(1) == 27:
                    break
            time.sleep(max(0.0, m.opt.timestep - (time.time() - t0)))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(headless_steps=int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--test" else None)
