# Oficina SundAI en MuJoCo (versión simplificada)

> Programa principal del proyecto: `python -m mission` (ver el `README.md` de la raíz).

Recreación simple (primitivas + colores planos) de una oficina real a partir de fotos de referencia (privadas, no incluidas en el repo), pensada para
entrenar un robot que lleve el vaso de agua de la cocina al escritorio.

| Parte | Qué hay | Archivo |
|---|---|---|
| 1 | Encimera de la cocina + **vaso de agua** | `parts/kitchen_counter.xml` |
| 2 | Mesa alta negra + 4 taburetes | `parts/kitchen_bar.xml` |
| 3 | Sala de reuniones con paredes de vidrio | `parts/meeting_room.xml` |
| 4-5 | Columna negra + escritorio más cercano con personas | `parts/open_office.xml` |
| 3-5 | Contexto: ventanales + ciudad, 2.º bloque de escritorios, personas de pie, sala de estar, columnas, oficinas de vidrio, lámparas | `parts/office_extras.xml` |
| — | Variante de validación con el escritorio a 0.85 m | `parts/open_office_highdesk.xml` (`office_highdesk.xml`, `office_g1_highdesk.xml`) |

`office.xml` es la oficina sola y `office_g1.xml` la oficina + Unitree G1 con cámara de cabeza (ver `AGENTS.md` en la raíz).
`office.xml` (incluye `common.xml` = materiales/clases, `base.xml` = piso, paredes de la cocina, luces).
Los `parts/*.xml` se **generan** con `tools/build_parts.py`: edita ese script y vuelve a correrlo.

## Comandos (desde la raíz del repo, con el entorno virtual activado)
Activar el entorno virtual antes de cualquier comando:
  - Windows (PowerShell): `.venv\Scripts\Activate.ps1`  ·  Git Bash: `source .venv/Scripts/activate`
  - Linux / macOS: `source .venv/bin/activate`
  - Si no existe: `python -m venv .venv` y luego `python -m pip install -r requirements.txt`
```
python sim/view.py                          # visor interactivo
python sim/tools/check_scene.py             # chequeo físico del vaso
python sim/tools/render.py sim/office.xml --cams all   # PNGs en sim/renders/
python sim/tools/build_parts.py             # regenerar parts/*.xml
python sim/view_pick.py                       # ver la secuencia: detectar, agarrar, retroceder, brazo en L
```

## Plano (metros; +x este, +y norte, z arriba; origen = esquina SO de la cocina)
- Cocina: x 0..3.6, y 0..5. Encimera en la pared norte, superficie a z = 0.92.
- Mesa alta: x 1.3..3.6, y 1.9..2.8, z = 1.05.
- Sala de reuniones: x -4.2..0, y 0..5 (vidrio al este y al sur).
- Escritorio con personas: x -8.3..-6.7, y -7.6..-3.4, z = 0.75. Columna en (-11.0, -7.2).

## Nombres útiles para la tarea
- `water_glass` (cuerpo libre, joint `water_glass_joint`): vaso de 12 cm, r = 3.6 cm, 0.45 kg, empieza en (1.60, 4.56, 0.98).
- Sites del vaso: `water_glass_center`, `water_glass_top`, `water_glass_bottom` (útiles para inclinación/derrame).
- `target_glass`: punto destino en el escritorio (-6.91, -4.70, 0.75), entre la persona de polo verde y la de camiseta blanca.
- `stop_counter` (1.50, 4.20, mirando al norte) y `stop_desk` (-6.61, -4.80, mirando al oeste): dónde se detiene el robot
  para agarrar y para dejar el vaso (ver `AGENTS.md`).
- `stop_counter_back` (1.50, 3.95, mirando al norte): adonde retrocede con el vaso levantado antes de poner el brazo en L.
- `robot_spawn`: zona de inicio sugerida en el piso de la cocina (0.7, 3.6, 0).
- Cámaras: `cam_parte1` … `cam_parte5` (vistas aproximadas de cada foto), `cam_overview`, `cam_topdown`.

## Agregar un robot
```python
import mujoco
spec = mujoco.MjSpec.from_file("sim/office.xml")
robot = mujoco.MjSpec.from_file("ruta/a/mi_robot.xml")
frame = spec.worldbody.add_frame(pos=[0.7, 3.6, 0])        # robot_spawn
frame.attach_body(robot.body("base"), "robot/", "")      # "base" = cuerpo raíz del robot
model = spec.compile()
```
Todo el mobiliario es estático (colisiona pero no se mueve); solo el vaso tiene joint libre.
Geom groups: 0 = colisión visible, 1 = decoración sin colisión, 2 = marcadores de la tarea, 4 = techos (ocultos).
