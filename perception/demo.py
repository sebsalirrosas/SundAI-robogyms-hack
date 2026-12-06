"""Demo: el robot se para en su marca frente a la encimera, busca el vaso y lo compara con la posición real.

Ejecutar desde la raíz del repo:   python perception/demo.py
Salida: JSON en pantalla + imagen perception/output/deteccion.png
"""
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # raíz del repo

import cv2
import mujoco
import numpy as np

from sim.g1_scene import build_model, reset_to_stand, site_pose
from perception.glass_perception import GlassPerception

OUT = pathlib.Path(__file__).resolve().parent / "output"

if __name__ == "__main__":
    m = build_model()
    d = mujoco.MjData(m)
    reset_to_stand(m, d, *site_pose(m, "stop_counter"))   # robot de pie sobre su marca

    perc = GlassPerception(m, d)
    res = perc.detect()
    print(json.dumps(res, indent=2))

    OUT.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT / "deteccion.png"), perc.annotated_image(res))
    print(f"Imagen guardada en {OUT / 'deteccion.png'}")

    # Validación contra la verdad del simulador (solo para comprobar; la detección no la usa)
    real_w = d.body("water_glass").xpos
    real_f = perc._to_frame(real_w)
    print("Centro real (", res["frame"], "):", np.round(real_f, 4))
    if res["found"]:
        err = np.linalg.norm(np.array(res["center"]) - real_f)
        print(f"Error: {err * 100:.1f} cm (std {res['std'] * 100:.1f} cm)  ->  {'OK' if err < 0.02 else 'REVISAR'} (objetivo < 2 cm)")
