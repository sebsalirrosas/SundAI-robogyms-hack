# AGENTS.md — SundAIHack (oficina en MuJoCo + Unitree G1)

Objetivo del proyecto: un Unitree G1 camina a la cocina, **detecta el vaso de agua con OpenCV**
usando su cámara de cabeza, lo agarra y lo lleva al escritorio (`target_glass`).

## Programa principal
`python -m mission` (paquete `mission/`, ver `README.md` en la raíz): máquina de estados con la misión completa
(caminar a la encimera → parar → detectar → agarrar → levantar → retroceder → brazo en L → caminar al escritorio
→ medir la mesa → acercarse → parar → entregar), en el visor. Todo lo ajustable está en `mission/config.py`; la política de caminata está en
`models/policies/unitree_rl_gym/motion.pt`. Las secciones de abajo documentan los módulos que usa.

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
| `models/unitree_g1_headcam/g1_with_hands_headcam.xml` | G1 con manos + cámara `head_cam` + site de agarre `right_grasp`, para reutilizar el robot en otros proyectos |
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
| `stop_counter_back` | (1.50, 3.95) | norte (+y), yaw 90° | retroceder con el vaso levantado antes de la L (la L necesita ≥ 0.20 m; 0.25 con margen) | — |
| `stop_desk` | (-6.61, -4.80) | oeste (−x), yaw 180° | dejar el vaso en `target_glass` | 0.40 m |

- Origen del site = posición xy de la pelvis; su eje x local = hacia dónde mira el robot (barra amarilla).
  Leer con `site_pose(m, "stop_counter")` → `((x, y), yaw_deg)`; `reset_to_stand(m, d, *site_pose(m, "stop_desk"))`.
- Elegidos con la geometría del G1 en pose stand: bajo 0.92 m el cuerpo sobresale 0.125 m delante de la pelvis
  (pies) y a la altura del escritorio solo 0.026 m (los pies entran bajo el escritorio); ancho con brazos 0.56 m;
  hombro derecho a 0.10 m a la derecha de la pelvis y 1.08 m de alto; alcance del brazo ≈ 0.48 m.
- Validado (`python sim/g1_scene.py`): sin penetraciones con muebles/personas en ambas paradas y el objeto
  (vaso / destino) dentro de la imagen de `head_cam`. Margen lateral en `stop_desk` ≈ 0.12 m por lado: llegar
  alineado (yaw ≈ 180°) y por el este.

## Agarre, retroceso y postura en L (`sim/grasp.py`, visor: `sim/view_pick.py`)
Mano derecha Dex3. Detección con `perception/` (OpenCV, cámara `g1/head_cam`, ver `perception/README.md`).
Secuencia (`run_pick_sequence`), desde `stop_counter`:
`detectar` → `grasp_glass` → `lift_glass` → `drag_base_to(stop_counter_back)` → `carry_pose_L`.
- `drag_base_to` **sustituye a la caminata**: arrastra la base anclada (weld a un mocap) con la fricción de los pies
  bajada a 0.02 para que patinen. Cuando exista la política de caminata, reemplazar esta llamada por caminar hasta
  `stop_counter_back` con el brazo quieto.
- La L deja el vaso 0.28 m delante de la pelvis a ~0.90 m de alto (codo 90°, antebrazo horizontal): en
  `stop_counter` choca con la encimera; desde `stop_counter_back` (0.25 m atrás) no.

**Uso:**
```python
from perception.glass_perception import GlassPerception
from sim.grasp import RightArmHand, run_pick_sequence, detection_from_perception, grasp_glass
ctl = RightArmHand(m, d)            # step_fn=... para meter la política de caminata/equilibrio en cada paso
ctl.hold_base(True)                 # sin política de equilibrio: ancla la pelvis
perc = GlassPerception(m, d)
reports = run_pick_sequence(m, d, ctl, perc)    # o fase a fase: grasp_glass(ctl, detection_from_perception(perc.detect()), perc) ...
```
**Validación (decide solo con señales que también tiene el robot real):**
| Fase | Cámara (detector) | Encoders / cinemática |
|---|---|---|
| `grasp` | el vaso sigue en su sitio (borde superior ±1.5 cm) y entre los dedos (xy a < 3 cm del site `right_grasp`) | dedos frenados > 0.3 rad antes del cierre ordenado |
| `lift` | el borde superior del vaso subió ≥ 70 % de lo levantado; xy a < 3 cm de la mano | dedos frenados; mano inclinada < 10° |
| `drag_back` | borde superior sin cambio (±1.5 cm), xy junto a la mano | dedos frenados; base a < 2 cm del destino; sin choques |
| `carry_L` | (no se usa: en la L el vaso queda en el borde de la imagen) | dedos frenados; mano < 10°; sin choques; codo y antebrazo informados |
- Con el vaso en la mano, `z_surface`/`height`/`upright` del detector **no son fiables** (supone que el vaso está
  apoyado: toma los dedos como superficie). Sí lo son el **borde superior** (`z_surface_world + height`) y el xy.
- Los valores `sim_*` del reporte (fuerzas de contacto, deslizamiento e inclinación reales del vaso) son verdad del
  simulador: solo informativos.
- Resultado de referencia (`python sim/grasp.py`): todo OK; el detector mide la subida del vaso 59 mm (real 58);
  L con codo 89° y antebrazo 0°. Prueba negativa (vaso movido tras detectarlo): `grasp` FALLA (dedos sin bloquear,
  vaso a 122 mm de la mano).

**Movimiento:** puntos de paso respecto de la pelvis + trayectoria de mínimo tirón + cinemática inversa
(mínimos cuadrados amortiguados sobre los 7 ejes del brazo, multi-arranque si hace falta) + actuadores de posición.
Cada movimiento aborta ante un contacto nuevo o si el brazo no sigue lo ordenado (> 2 cm). La mano se abre/cierra
con posiciones fijas; al cerrar sobre el vaso los dedos se frenan y aprietan con la fuerza máxima del actuador.
Constantes: `CARRY_L_PELVIS`, `HAND_OPEN`, `HAND_CLOSED`, `PREGRASP_BACK`, `LIFT_HEIGHT`, `READY_X/Y`,
`FINGERS_BLOCKED_MIN`, `VIS_XY_TOL`, `VIS_TOP_TOL`, `DRAG_FOOT_FRICTION`.

## Comandos útiles
```
python -m mujoco.viewer --mjcf=sim/office_g1.xml   # visor: oficina + G1 (el robot cae sin controlador)
python sim/view.py                  # visor: solo oficina
python sim/g1_scene.py              # valida las paradas + renderiza head_cam en stop_counter (sim/renders/g1_head_cam_*.png)
python sim/tools/check_scene.py     # estabilidad física del vaso (sin robot)
python sim/tools/make_g1_headcam.py # regenera models/unitree_g1_headcam/ (tras cambiar la cámara o actualizar Menagerie)
python sim/view_pick.py [--speed 1] [--cam]     # VER en el visor: detectar, agarrar, levantar, arrastrar atrás, L
python sim/grasp.py [--fake --noise 0.01]       # la misma secuencia sin ventana (reportes + sim/renders/g1_grasp_result.png)
```

## Quedarse quieto y altura desconocida (dic 2026)

- **Quieto sin anclaje:** `mission/balance.py` ejecuta la política `GR00T-WholeBodyControl-Balance.onnx` de NVIDIA
  (`models/policies/gr00t_wbc/`). Entrada: 86 valores × 6 pasos de historial (comando, giroscopio y gravedad de la
  pelvis, 29 articulaciones del cuerpo en el orden de `BODY_JOINTS`, última acción). Salida: 15 objetivos (piernas +
  cintura) a 50 Hz con las ganancias de `g1_gear_wbc.yaml`. `Robot.balance()` la activa y `Robot.walk()` devuelve
  piernas y cintura a la política de Unitree.
- **Sin ayudas de simulación en la misión:** la base nunca se ancla ni se desliza. Los estados PARAR_EN_ENCIMERA y
  PARAR_EN_ESCRITORIO solo activan Balance donde terminó la caminata e informan el error respecto de la parada
  (≈ 5 cm en la encimera, ≈ 10 cm en el escritorio); la cámara y el brazo absorben ese error. `Robot.hold()` (anclar
  la pelvis) solo se usa para dejar quieta la escena final en el visor. Lo único que se supone conocido es la
  posición del robot y de las paradas.
- **Altura de la mesa con la cámara:** `perception/surface.measure_surface(perc, xy)` proyecta la profundidad a 3D,
  toma los puntos a < 15 cm del (x, y) del destino, descarta los de la mano (filtro propio por cinemática) y devuelve
  la altura dominante. La usan MEDIR_MESA (desde ~1.2 m, para subir el vaso sobre la mesa antes de acercarse) y
  ENTREGAR (de cerca). `place_glass` termina con un descenso lento hasta que la mano deja de seguir la orden.
- **Validación:** `python -m mission --high-desk` usa `sim/office_g1_highdesk.xml` (escritorio a 0.85 m).
- **Retroceso (RETROCEDER):** `Navigator.walk_to(backward=True)` retrocede recto (vy = 0) a velocidad constante
  `back_min_speed` = 0.17 m/s; con el vaso levantado la política no sigue órdenes lentas (−0.11 m/s ≈ 0.04 m/s real).
  Si la distancia no mejora 1 cm en `back_stall_time` = 2.5 s, el estado termina con **AVISO** (`StateResult.warning`)
  y la misión sigue con BRAZO_EN_L; si BRAZO_EN_L falla, falla la misión.
- **Ambiente de contexto:** `sim/parts/office_extras.xml` (generado por `office_extras()` en `build_parts.py`):
  fachada de ventanales + ciudad, segundo bloque de escritorios, personas de pie, sala de estar, columnas, oficinas
  de vidrio y lámparas. Colores de baja saturación a propósito: el detector del vaso busca agua celeste.
- **Video:** `python -m mission.record` → `docs/media/mission.mp4` (H.264, `imageio-ffmpeg`) y `mission.gif` (Pillow).
  Empieza con una toma del escritorio y la voz `docs/media/intro_voice.wav` («¡Peter, mi coñac!», voz sintética de
  Windows "Microsoft Sabina"); el audio se mezcla con el ffmpeg de `imageio-ffmpeg`. Sin ese archivo no hay intro.
- **Imágenes del README:** `python docs/make_images.py` ejecuta la misión una vez y regenera todo `docs/img/`
  (vista general, ruta caminada, seis momentos de la misión y lo que ve la cámara); con `--from-states` solo vuelve
  a renderizar tras cambiar un encuadre. Correrlo de nuevo cuando cambie la escena o la misión.
- **Fotos reales de la oficina: privadas.** La carpeta `Imagenes/` está en `.gitignore`; no subirla ni usar esas
  fotos (ni recortes o comparaciones) en el README, videos o documentos. Las imágenes del repo son solo renders.
