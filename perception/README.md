# Percepción del vaso (OpenCV + cámara de cabeza del G1)

El robot se para en su marca `stop_counter`, la cámara `g1/head_cam` toma la foto y el módulo
devuelve dónde está el vaso de agua en la imagen y en el mundo.

## Cómo funciona
1. **Detección (OpenCV)**: busca el color celeste del agua (HSV) y comprueba que la zona tenga forma de vaso
   (compacta, algo más alta que ancha). Eso da el recuadro, el centro en píxeles y una confianza de 0 a 1.
2. **Posición 3D**: con la profundidad de la cámara convierte los píxeles del vaso en puntos 3D del mundo.
   Mide la mesa justo debajo del vaso (z_surface), el punto más alto (alto) y el ancho (radio).
   Como la cámara ve la cara delantera, avanza un radio para llegar al centro del vaso.
   Si es más ancho que alto, está volcado (upright = false).

## Comandos (desde la raíz del repo)
```
python perception/demo.py       # detecta, imprime el JSON y guarda perception/output/deteccion.png
python perception/validate.py   # 27 pruebas: vaso en varias posiciones, robot girado, volcado y sin vaso
```
Resultado de la validación: 27/27 correctos. Centro con error < 0.5 cm, radio ±0.4 cm, alto y superficie exactos al mm.

## Uso para el módulo de movimiento
```python
from perception.glass_perception import GlassPerception
perc = GlassPerception(m, d)          # m, d de sim/office_g1.xml, con el robot quieto en stop_counter
res = perc.detect()                   # dict; texto JSON con perc.detect_json()
if res["found"] and res["upright"]:
    x, y, z = res["center"]           # centro del vaso en el marco del robot (g1/pelvis)
```
Ejemplo de salida (robot en `stop_counter`):
```json
{"found": true, "center": [0.3598, -0.1007, 0.19], "frame": "g1/pelvis",
 "radius": 0.034, "height": 0.12, "z_surface": 0.13, "upright": true,
 "std": 0.0057, "stamp": 0.0,
 "confidence": 1.0, "pixel": [434.3, 270.9], "bbox": [392, 215, 90, 116],
 "center_world": [1.6007, 4.5598, 0.98], "z_surface_world": 0.92}
```
| Campo | Contenido |
|---|---|
| `found` | `true`/`false`. Si es `false`, el resto es `null`: no intentar agarrar |
| `center` | centro del vaso (x, y, z) en metros, en el marco `frame` |
| `frame` | marco de `center` y `z_surface`: `g1/pelvis` (x adelante, y izquierda, z arriba). Cambiable con `GlassPerception(m, d, frame=...)` |
| `radius`, `height` | medidas estimadas del vaso [m] (reales: 0.036 y 0.12) |
| `z_surface` | altura de la superficie de apoyo [m], en `frame` (en el mundo: `z_surface_world`) |
| `upright` | `true` si el vaso está de pie; si es `false`, abortar |
| `std` | incertidumbre de `center` (1 sigma) [m] |
| `stamp` | tiempo de simulación de la imagen [s] (`d.time`) |
| extra | `confidence` (0..1), `pixel` (u, v), `bbox` (x, y, ancho, alto), `center_world` |

Detectar con el robot quieto: caminando, la cámara oscila.
