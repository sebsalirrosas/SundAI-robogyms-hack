"""Módulo de percepción del vaso: cámara de cabeza del G1 -> posición y medidas del vaso.

Uso (módulo de movimiento):
    from perception.glass_perception import GlassPerception
    perc = GlassPerception(m, d)          # m, d = MjModel, MjData de sim/office_g1.xml
    res = perc.detect()                   # dict (JSON con perc.detect_json())
    if res["found"] and res["upright"]:
        x, y, z = res["center"]           # centro del vaso en res["frame"] (por defecto g1/pelvis)

Campos de salida:
    found      bool      ¿se ve el vaso?
    center     [x,y,z]   centro del vaso [m] en el marco `frame`
    frame      str       cuerpo de referencia de `center` (por defecto "g1/pelvis")
    radius     float     radio estimado [m]
    height     float     alto estimado [m]
    z_surface  float     altura de la superficie de apoyo [m], en el marco `frame`
    upright    bool      True si el vaso está de pie
    std        float     incertidumbre de `center` (1 sigma) [m]
    stamp      float     tiempo de simulación de la imagen [s]
  extra: confidence (0..1), pixel [u,v], bbox [x,y,w,h], center_world, z_surface_world
"""
import json

import cv2
import mujoco
import numpy as np

from sim.g1_scene import CAM_H, CAM_W, HEAD_CAM, camera_intrinsics, render_head_rgbd
from perception.detector import detect_glass, draw

NOMINAL_RADIUS = 0.036   # m, solo como valor inicial (sim/README.md)
SIGMA_CAL = 0.005        # m, error sistemático medido en validate.py (≈0.6 cm de media)


class GlassPerception:
    def __init__(self, m, d, cam=HEAD_CAM, frame="g1/pelvis"):
        self.m, self.d, self.cam, self.frame = m, d, cam, frame
        self.renderer = mujoco.Renderer(m, CAM_H, CAM_W)
        self.K = camera_intrinsics(m, cam)
        self.last_rgb, self.last_det = None, None

    # ---------- geometría ----------
    def _pixels_to_world(self, u, v, depth):
        z = depth[v, u]
        ok = z < 10.0                                          # descarta el fondo infinito
        u, v, z = u[ok], v[ok], z[ok]
        x = (u - self.K[0, 2]) / self.K[0, 0] * z
        y = (v - self.K[1, 2]) / self.K[1, 1] * z
        p_cam = np.stack([x, -y, -z], axis=1)                  # OpenCV -> marco de cámara MuJoCo
        c = self.d.cam(self.cam)
        return c.xpos + p_cam @ c.xmat.reshape(3, 3).T

    def _to_frame(self, p_world):
        b = self.d.body(self.frame)
        return b.xmat.reshape(3, 3).T @ (np.asarray(p_world) - b.xpos)

    def _estimate(self, det, depth, z_surface_hint=None):
        """Devuelve (centro_mundo, radio, alto, z_superficie_mundo, de_pie, std) o None.
        `z_surface_hint`: altura de la superficie ya medida (p. ej. perception/surface.py); se usa solo si no se
        ve mesa debajo del vaso (vaso cortado en el borde inferior de la imagen)."""
        cam_pos = self.d.cam(self.cam).xpos
        # 1) puntos del agua (máscara de color) -> primera estimación del eje del vaso
        v, u = np.nonzero(det.mask)
        water = self._pixels_to_world(u, v, depth)
        if len(water) < 20:
            return None
        surf = np.median(water, axis=0)
        ray = surf - cam_pos
        ray[2] = 0.0
        ray /= np.linalg.norm(ray) + 1e-9
        axis0 = surf + NOMINAL_RADIUS * ray

        # 2) superficie de apoyo: píxeles justo debajo del recuadro (la encimera)
        x, y, w, h = det.bbox
        uu, vv = np.meshgrid(np.arange(x, x + w), np.arange(y + h, min(y + h + max(h // 3, 8), CAM_H)))
        below = self._pixels_to_world(uu.ravel(), vv.ravel(), depth)
        below = below[below[:, 2] < surf[2]]
        if len(below) >= 10:
            z_surf = float(np.median(below[:, 2]))
        elif z_surface_hint is not None:
            z_surf = float(z_surface_hint)
        else:
            return None

        # 3) todo el vaso (agua + cristal): píxeles de una zona ampliada cerca del eje y sobre la mesa
        x0, x1 = max(x - w // 2, 0), min(x + w + w // 2, CAM_W)
        y0, y1 = max(y - h, 0), min(y + h, CAM_H)
        uu, vv = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        pts = self._pixels_to_world(uu.ravel(), vv.ravel(), depth)
        horiz = np.linalg.norm(pts[:, :2] - axis0[:2], axis=1)
        glass = pts[(horiz < 0.09) & (pts[:, 2] > z_surf + 0.004)]
        if len(glass) < 20:
            return None

        # 4) medidas: alto = punto más alto - mesa; radio = mitad del ancho visto de lado
        top = float(np.percentile(glass[:, 2], 99))
        height = top - z_surf
        side = np.array([-ray[1], ray[0], 0.0])                # horizontal, perpendicular al rayo
        lat = (glass - axis0) @ side
        width = float(np.percentile(lat, 99) - np.percentile(lat, 1))
        radius = width / 2
        upright = height > 1.2 * width                         # de pie: más alto que ancho

        # 5) centro: superficie visible + radio estimado hacia dentro; z = mitad del alto
        center = surf + radius * ray
        center[2] = z_surf + height / 2

        # 6) incertidumbre: error sistemático + resolución de un píxel a esa distancia + dispersión del ajuste
        dist = float(np.linalg.norm(center - cam_pos))
        sigma_px = 2 * dist / self.K[0, 0]
        sigma_fit = float(np.std(water @ side)) / np.sqrt(len(water))
        std = float(np.sqrt(SIGMA_CAL ** 2 + sigma_px ** 2 + sigma_fit ** 2 + (radius - NOMINAL_RADIUS) ** 2))
        return center, radius, height, z_surf, bool(upright), std

    # ---------- API ----------
    def detect(self, z_surface_hint=None):
        stamp = round(float(self.d.time), 4)
        rgb, depth = render_head_rgbd(self.m, self.d, self.renderer, self.cam)
        det = detect_glass(rgb)
        self.last_rgb, self.last_det = rgb, det
        out = {"found": False, "center": None, "frame": self.frame, "radius": None, "height": None,
               "z_surface": None, "upright": None, "std": None, "stamp": stamp,
               "confidence": 0.0, "pixel": None, "bbox": None, "center_world": None, "z_surface_world": None}
        est = self._estimate(det, depth, z_surface_hint) if det is not None else None
        if est is None:
            return out
        c_w, radius, height, z_surf, upright, std = est
        c_f = self._to_frame(c_w)
        zs_f = self._to_frame([c_w[0], c_w[1], z_surf])[2]
        r4 = lambda a: [round(float(t), 4) for t in a]
        out.update(found=True, center=r4(c_f), radius=round(radius, 4), height=round(height, 4),
                   z_surface=round(float(zs_f), 4), upright=upright, std=round(std, 4),
                   confidence=det.confidence, pixel=[round(float(t), 1) for t in det.center], bbox=[int(b) for b in det.bbox],
                   center_world=r4(c_w), z_surface_world=round(z_surf, 4))
        return out

    def detect_json(self):
        return json.dumps(self.detect())

    def annotated_image(self, res=None):
        """Imagen BGR con recuadro, centro y datos dibujados."""
        txt = None
        if res and res["found"]:
            x, y, z = res["center"]
            txt = (f"{res['frame']}: ({x:.3f}, {y:.3f}, {z:.3f}) m  +-{res['std']*100:.1f} cm  "
                   f"{'de pie' if res['upright'] else 'VOLCADO'}")
        img = draw(self.last_rgb, self.last_det, txt)
        if res and res["found"]:
            cv2.putText(img, f"r={res['radius']*100:.1f} cm  h={res['height']*100:.1f} cm", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return img
