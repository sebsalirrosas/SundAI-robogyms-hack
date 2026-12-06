"""Validación contra la verdad del simulador: vaso en varias posiciones, robot girado sobre su marca,
vaso volcado y sin vaso.     python perception/validate.py
Guarda una imagen por caso en perception/output/validacion/ y un mosaico en perception/output/validacion.png
Criterios: centro < 2 cm, radio y alto < 1 cm, superficie < 1 cm, upright correcto, error <= 3*std.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import cv2
import mujoco
import numpy as np

from sim.g1_scene import CAM_H, CAM_W, build_model, reset_to_stand, site_pose, world_to_pixel
from perception.glass_perception import GlassPerception

BASE = np.array([1.60, 4.56, 0.98])          # posición inicial del vaso (centro)
R, H, Z_COUNTER = 0.036, 0.12, 0.92          # medidas reales (sim/README.md)
OFFSETS = [(0, 0), (-0.15, 0), (0.15, 0), (0, 0.15), (-0.2, 0.2), (0.2, 0.15), (0.1, -0.1)]
YAWS = [-15, 0, 15]                          # giros del robot sobre su marca stop_counter
QUAT_TIPPED = [np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]   # 90° sobre x: vaso tumbado


def place_glass(m, d, xyz, quat=(1, 0, 0, 0)):
    adr = m.jnt_qposadr[m.joint("water_glass_joint").id]
    d.qpos[adr:adr + 3] = xyz
    d.qpos[adr + 3:adr + 7] = quat
    mujoco.mj_forward(m, d)


def in_view(m, d, p):
    u, v, _ = world_to_pixel(p, m, d)
    return 0 <= u < CAM_W and 0 <= v < CAM_H


def check(perc, m, d, expect_upright=True):
    """Devuelve (ok, texto) comparando la detección con la verdad."""
    res = perc.detect()
    check.last = res
    real_w = d.body("water_glass").xpos.copy()
    if not in_view(m, d, real_w) or real_w[2] < 0:
        return (not res["found"]), f"fuera de vista -> found={res['found']}"
    if not res["found"]:
        return False, "NO ENCONTRADO"
    real_f = perc._to_frame(real_w)
    e = np.linalg.norm(np.array(res["center"]) - real_f)
    ok_up = res["upright"] == expect_upright
    if not expect_upright:                   # tumbado: solo importa detectarlo y abortar
        return ok_up, f"upright={res['upright']} (esperado False)"
    zs_err = abs(res["z_surface_world"] - Z_COUNTER)
    ok = (e < 0.02 and abs(res["radius"] - R) < 0.01 and abs(res["height"] - H) < 0.01
          and zs_err < 0.01 and ok_up and e <= 3 * res["std"])
    return ok, (f"err {e*100:4.2f} cm (std {res['std']*100:.1f})  r {res['radius']*100:.1f}  "
                f"h {res['height']*100:.1f}  sup {res['z_surface_world']:.3f}  upright={res['upright']}")


if __name__ == "__main__":
    m = build_model()
    d = mujoco.MjData(m)
    xy, yaw0 = site_pose(m, "stop_counter")
    perc = GlassPerception(m, d)
    out = pathlib.Path(__file__).resolve().parent / "output" / "validacion"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    n_ok = total = 0
    for yaw in YAWS:
        for off in OFFSETS + ["volcado", "sin vaso"]:
            reset_to_stand(m, d, xy, yaw0 + yaw)
            if off == "sin vaso":
                place_glass(m, d, [1.6, 4.56, -3.0])                    # escondido bajo el piso
                ok, txt = check(perc, m, d)
            elif off == "volcado":
                place_glass(m, d, [1.6, 4.56, Z_COUNTER + R], QUAT_TIPPED)
                ok, txt = check(perc, m, d, expect_upright=False)
            else:
                place_glass(m, d, BASE + [off[0], off[1], 0])
                ok, txt = check(perc, m, d)
            total += 1
            n_ok += ok
            print(f"yaw {yaw:+3d}  {str(off):13s} {'OK   ' if ok else 'FALLO'} {txt}")
            img = perc.annotated_image(check.last)
            label = f"{total:02d} giro {yaw:+d}  {off}  {'OK' if ok else 'FALLO'}"
            cv2.rectangle(img, (0, 40), (640, 72), (0, 0, 0), cv2.FILLED)
            cv2.putText(img, label, (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0) if ok else (0, 0, 255), 2)
            name = f"{total:02d}_giro{yaw:+d}_{str(off).replace(' ', '').replace(',', '_').strip('()')}.png"
            cv2.imwrite(str(out / name), img)
            tiles.append(cv2.resize(img, (320, 240)))
    # mosaico: 9 columnas (casos) x 3 filas (giros del robot)
    rows = [np.hstack(tiles[i:i + 9]) for i in range(0, len(tiles), 9)]
    cv2.imwrite(str(out.parent / "validacion.png"), np.vstack(rows))
    print(f"\nAciertos: {n_ok}/{total}")
    print(f"Imágenes: {out}  |  mosaico: {out.parent / 'validacion.png'}")

