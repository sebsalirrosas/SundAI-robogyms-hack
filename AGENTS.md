# AGENTS.md — SundAIHack (oficina en MuJoCo + Unitree G1)

Objetivo del proyecto: un Unitree G1 camina a la cocina, **detecta el vaso de agua con OpenCV**
usando su cámara de cabeza, lo agarra y lo lleva al escritorio (`target_glass`).

## Entorno
- Python 3.13 (versión probada) con las dependencias fijadas en `requirements.txt` (MuJoCo 4.1.0, numpy, OpenCV). Ejecutar los comandos desde la **raíz del repo**.
- Activar el entorno virtual antes de cualquier comando:
  - Windows (PowerShell): `.venv\Scripts\Activate.ps1`  ·  Git Bash: `source .venv/Scripts/activate`
  - Linux / macOS: `source .venv/bin/activate`
  - Si no existe: `python -m venv .venv` y luego `python -m pip install -r requirements.txt`
## Modelos (todo es MJCF puro: se puede abrir con cualquier herramienta, sin Python)
| Archivo | Qué es |
|---|---|
| `sim/office.xml` | Oficina sola (ver `sim/README.md` para plano y nombres) |
| `sim/office_g1.xml` | **Oficina + G1 con cámara** (escena principal para la tarea; nombres del robot con prefijo `g1/`) |
| `models/unitree_g1_headcam/g1_with_hands_headcam.xml` | G1 con manos + cámara `head_cam`, para reutilizar el robot en otros proyectos |
| `models/unitree_g1_headcam/scene_headcam.xml` | El mismo robot sobre un piso simple |
| `models/mujoco_menagerie/unitree_g1/` | Modelo original de Menagerie (commit 526cc49, BSD-3). **No editar.** |

`models/unitree_g1_headcam/` es **generado** por `sim/tools/make_g1_headcam.py` a partir de Menagerie
(copia + 2 cambios: ruta de mallas y la línea `<camera>`). Para cambiar la cámara, editar `HEAD_CAM` en ese
script y volver a correrlo; no editar el XML generado a mano.

## Cargar oficina + G1 + cámara
Si tu script no está en la raíz del repo, agrega la raíz al path de forma relativa (sin rutas absolutas):
```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # parents[N]: N = niveles hasta la raíz
```
```python
import mujoco
from sim.g1_scene import build_model, reset_to_stand, render_head_rgbd, pixel_to_world, world_to_pixel, camera_intrinsics
m = build_model()                      # = mujoco.MjModel.from_xml_path("sim/office_g1.xml")
d = mujoco.MjData(m)
reset_to_stand(m, d, xy=(1.60, 4.00), yaw_deg=90)   # pose "stand" frente al vaso
rgb, depth = render_head_rgbd(m, d)    # rgb uint8 480x640x3, depth float32 480x640 [m]
```
- Todos los elementos del robot llevan prefijo `g1/` (p. ej. `g1/pelvis`, `g1/floating_base_joint`, keyframe `g1/stand`).
- El keyframe `g1/stand` guarda la base en el origen mirando a +x: **usar `reset_to_stand`**, que coloca la base en (xy, yaw) a z = 0.79.

## La cámara de cabeza `g1/head_cam`
El modelo de Menagerie **no trae cámara** (solo IMUs). La cámara está **declarada en el XML del robot**
`models/unitree_g1_headcam/g1_with_hands_headcam.xml` (dentro de `<body name="torso_link">`), emulando la
RealSense D435 de la cara del G1 real. Nombre: `head_cam` en el modelo del robot solo, `g1/head_cam` en `sim/office_g1.xml`.

| Propiedad | Valor |
|---|---|
| Nombre en el modelo compilado | `g1/head_cam` |
| Cuerpo padre | `g1/torso_link` (la cabeza es una malla fija a este cuerpo, no un cuerpo aparte) |
| Posición en el marco de `torso_link` | `[0.09, 0.0, 0.40]` m (1 cm delante de la cara; malla de la cabeza: x ≤ 0.078, z 0.281–0.487) |
| Orientación (`xyaxes`) | `[0, -1, 0, 0.643, 0, 0.766]` → mira hacia adelante, **inclinada 40° hacia abajo** |
| Altura sobre el piso (pose stand) | ≈ 1.234 m (el robot mide 1.32 m) |
| `fovy` (vertical) | 58° (≈ profundidad D435) |
| Resolución recomendada | 640 × 480 (`CAM_W`, `CAM_H`) → FOV horizontal ≈ 73° |
| Intrínsecos K (640×480) | fx = fy = 432.97, cx = 319.5, cy = 239.5 (`camera_intrinsics(m)`) |

Se mueve con el torso: la pose en el mundo **cambia en cada paso**. Leerla siempre del cuadro actual:
`d.cam("g1/head_cam").xpos` (posición) y `d.cam("g1/head_cam").xmat.reshape(3,3)` (rotación).

### Convenciones (importante)
- Marco de cámara MuJoCo: x derecha, **y arriba**, mira hacia **−z**. OpenCV: x derecha, **y abajo**, mira hacia **+z**.
  Conversión: `p_mujoco_cam = (x_cv, -y_cv, -z_cv)`; `p_mundo = cam_xpos + cam_xmat @ p_mujoco_cam`.
- `depth` = distancia **a lo largo del eje óptico** (z de OpenCV), en metros, no distancia euclídea al rayo.
- La imagen sale con fila 0 arriba (u = columna, v = fila); K usa centros de píxel en enteros.
- `pixel_to_world(u, v, depth, m, d)` y `world_to_pixel(p, m, d)` ya implementan esto.
  Validado: puntos de superficie (encimera, cara del vaso) se recuperan con error < 1 mm.

### Gotchas para la detección del vaso
- **La profundidad mide la superficie frontal del vaso, no su centro**: al centro del vaso le faltan ~4 cm
  (radio 0.036 m). Corregir avanzando el radio en la dirección horizontal del rayo, o usar los píxeles del borde.
- El vaso es casi transparente; **segmentar el agua** (celeste, rgba ≈ 0.55 0.75 0.95) en HSV. Con el robot en
  (1.60, 4.00) mirando al norte, el agua aparece cerca del centro superior (OpenCV HSV 90–115: ~3900 píxeles, centroide ≈ (319, 158)).
- Distractores cercanos: vasos de papel (cilindro beige, arriba a la izquierda), jabón azul junto al lavadero
  (x = 2.62), frigobar acero y la sombra del robot (abajo).
- `render_head_rgbd` oculta **todos los sites** (marcadores `glass_spawn`, `target_glass`, `robot_spawn` son discos
  de color que contaminarían la segmentación), los colisionadores del G1 (grupo 3) y los techos (grupo 4).
  Las mallas visuales del G1 están en el grupo 2 (no ocultarlo: se verían desaparecer las manos).
- Detectar con el robot **quieto**: caminando la cámara oscila.

## Verdad de referencia (para evaluar la detección, no para usarla en la política)
- Vaso: cuerpo `water_glass` (joint libre `water_glass_joint`), centro inicial (1.60, 4.56, 0.98), radio 0.036 m,
  alto 0.12 m. Sites: `water_glass_center`, `water_glass_top`, `water_glass_bottom`.
- Superficie de la encimera z = 0.92; frente de la encimera y = 4.38. Escritorio destino: site `target_glass`
  (-6.91, -4.70, 0.751), entre la persona de polo verde y la de camiseta blanca (lado este del escritorio).

## Puntos de parada del robot (sites en el piso, definidos en `sim/tools/build_parts.py`)
| Site | Pelvis (x, y) | Mira hacia | Para qué | Hombro der. → objeto |
|---|---|---|---|---|
| `robot_spawn` | (0.70, 3.60) | norte (+y) | inicio | — |
| `stop_counter` | (1.50, 4.20) | norte (+y), yaw 90° | agarrar `water_glass` | 0.37 m |
| `stop_desk` | (-6.61, -4.80) | oeste (−x), yaw 180° | dejar el vaso en `target_glass` | 0.40 m |

- Origen del site = posición xy de la pelvis; su eje x local = hacia dónde mira el robot (barra amarilla).
  Leer con `site_pose(m, "stop_counter")` → `((x, y), yaw_deg)`; `reset_to_stand(m, d, *site_pose(m, "stop_desk"))`.
- Elegidos con la geometría del G1 en pose stand: bajo 0.92 m el cuerpo sobresale 0.125 m delante de la pelvis
  (pies) y a la altura del escritorio solo 0.026 m (los pies entran bajo el escritorio); ancho con brazos 0.56 m;
  hombro derecho a 0.10 m a la derecha de la pelvis y 1.08 m de alto; alcance del brazo ≈ 0.48 m.
- Validado (`python sim/g1_scene.py`): sin penetraciones con muebles/personas en ambas paradas y el objeto
  (vaso / destino) dentro de la imagen de `head_cam`. Margen lateral en `stop_desk` ≈ 0.12 m por lado: llegar
  alineado (yaw ≈ 180°) y por el este.

## Comandos útiles
```
python -m mujoco.viewer --mjcf=sim/office_g1.xml   # visor: oficina + G1 (el robot cae sin controlador)
python sim/view.py                  # visor: solo oficina
python sim/g1_scene.py              # valida las paradas + renderiza head_cam en stop_counter (sim/renders/g1_head_cam_*.png)
python sim/tools/check_scene.py     # estabilidad física del vaso (sin robot)
python sim/tools/make_g1_headcam.py # regenera models/unitree_g1_headcam/ (tras cambiar la cámara o actualizar Menagerie)
```
