"""Detección del vaso de agua en una imagen RGB con OpenCV (sin entrenamiento).

Idea: el agua del vaso es celeste (HSV H≈100, S≈65, V≈177). Nada más en la oficina tiene
ese color con ese brillo. Se buscan zonas de ese color y se puntúan por su forma.
"""
from dataclasses import dataclass

import cv2
import numpy as np

# Rango HSV de OpenCV (H 0-180). Medido en la escena: vaso H=100 S=65 V=177.
# Excluye: encimera negra (V≈10), pared gris (S≈3), vasos de papel beige (H≈17).
HSV_LOW = np.array([88, 30, 90])
HSV_HIGH = np.array([115, 200, 255])
MIN_AREA_PX = 150          # zonas más pequeñas se ignoran (ruido / vaso demasiado lejos)
CONF_THRESHOLD = 0.5       # por debajo de esto: "no encontrado"


@dataclass
class Detection2D:
    bbox: tuple            # (x, y, ancho, alto) en píxeles
    center: tuple          # (u, v) centro del vaso en la imagen
    confidence: float      # 0..1
    mask: np.ndarray       # máscara booleana HxW de los píxeles del vaso


def color_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, HSV_LOW, HSV_HIGH)
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return mask


def _shape_score(contour):
    """Puntúa qué tan 'vaso' parece una zona: compacta (sólida) y algo más alta que ancha."""
    area = cv2.contourArea(contour)
    hull = cv2.contourArea(cv2.convexHull(contour)) or 1.0
    solidity = area / hull                                   # vaso ≈ 0.95
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    aspect = max(w, h) / max(min(w, h), 1e-6)                # vaso de pie visto en perspectiva ≈ 1.0–2.5
    s_solid = np.clip((solidity - 0.6) / 0.3, 0, 1)
    s_aspect = 1.0 if 1.0 <= aspect <= 2.8 else float(np.clip(1 - (aspect - 2.8) / 2, 0, 1))
    s_size = float(np.clip(area / 1500, 0, 1))               # cuanto más grande, más fiable
    return 0.45 * s_solid + 0.35 * s_aspect + 0.20 * s_size


def detect_glass(rgb):
    """Devuelve la mejor Detection2D o None si no hay vaso con confianza suficiente."""
    mask = color_mask(rgb)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_score = None, 0.0
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA_PX:
            continue
        score = _shape_score(c)
        if score > best_score:
            best, best_score = c, score
    if best is None or best_score < CONF_THRESHOLD:
        return None
    x, y, w, h = cv2.boundingRect(best)
    M = cv2.moments(best)
    center = (M["m10"] / M["m00"], M["m01"] / M["m00"])
    obj_mask = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(obj_mask, [best], -1, 255, cv2.FILLED)
    return Detection2D((x, y, w, h), center, round(float(best_score), 3), (obj_mask > 0) & (mask > 0))


def draw(rgb, det, text_3d=None):
    """Dibuja la detección sobre una copia de la imagen (BGR, lista para cv2.imwrite)."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if det is None:
        cv2.putText(img, "VASO NO ENCONTRADO", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return img
    x, y, w, h = det.bbox
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    u, v = map(int, det.center)
    cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.putText(img, f"vaso {det.confidence:.2f}", (x, max(y - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if text_3d:
        cv2.putText(img, text_3d, (10, img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return img
