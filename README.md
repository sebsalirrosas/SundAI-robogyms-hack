# SundAI Hack — un Unitree G1 lleva un vaso de agua en la oficina (MuJoCo)

Un robot humanoide **Unitree G1** con manos camina hasta la cocina, **detecta un vaso de agua con su cámara**
(OpenCV), lo **agarra**, lo levanta, retrocede, lo lleva con el **brazo en L** hasta el escritorio donde trabaja
el equipo y lo **deja sobre la mesa**. Todo ocurre en una recreación simplificada de la oficina hecha a partir
de fotos (`Imagenes/`).

![Agarre, brazo en L y entrega](docs/img/mision.png)

## Ejecutar

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1   ·   Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt

python -m mission            # misión completa en el visor de MuJoCo  <- el programa principal
```

| Opción | Qué hace |
|---|---|
| `--speed 2` | reproduce más rápido (1 = tiempo real) |
| `--cam` | abre además la cámara del robot con la detección del vaso |
| `--from-counter` | empieza de pie frente al vaso (salta la primera caminata) |
| `--stop-after ESTADO` | se detiene después de un estado (p. ej. `LEVANTAR`) |
| `--no-assist` | desactiva la alineación asistida en las paradas (muestra el error real de la caminata) |
| `--headless` | sin ventana: solo consola (pruebas rápidas, ~12 s) |

En el visor, la cámara sigue al robot y arriba a la izquierda se ve el **estado actual**; en la consola, el
reporte de cada estado y un resumen final. Si un estado falla, la misión se detiene ahí, explica por qué y
la escena queda abierta para inspeccionarla. Cierra la ventana para terminar.

## Secuencia de estados (`mission/states.py`)

```mermaid
stateDiagram-v2
    [*] --> CAMINAR_A_ENCIMERA
    CAMINAR_A_ENCIMERA --> ALINEAR_EN_ENCIMERA
    ALINEAR_EN_ENCIMERA --> DETECTAR_VASO
    DETECTAR_VASO --> AGARRAR
    AGARRAR --> LEVANTAR
    LEVANTAR --> RETROCEDER
    RETROCEDER --> BRAZO_EN_L
    BRAZO_EN_L --> CAMINAR_A_ESCRITORIO
    CAMINAR_A_ESCRITORIO --> ALINEAR_EN_ESCRITORIO
    ALINEAR_EN_ESCRITORIO --> ENTREGAR
    ENTREGAR --> [*]
    note right of AGARRAR : cualquier estado que falla -> FALLIDA
```

| Estado | Qué hace | Cómo se valida |
|---|---|---|
| CAMINAR_A_ENCIMERA | política de caminata hasta `stop_counter`, mirando al vaso | error de posición / rumbo |
| ALINEAR_EN_ENCIMERA | queda quieto (base anclada) y corrige los ~5 cm finales* | — |
| DETECTAR_VASO | cámara de la cabeza + OpenCV → centro, radio, alto, superficie | vaso encontrado y de pie |
| AGARRAR | brazo derecho por cinemática inversa, mano Dex3 rodea el vaso | dedos frenados + la cámara ve el vaso entre los dedos |
| LEVANTAR | sube 6 cm | la cámara ve subir el borde del vaso |
| RETROCEDER | camina hacia atrás hasta `stop_counter_back` con el vaso | el vaso sigue en la mano (dedos) |
| BRAZO_EN_L | codo a 90°, antebrazo horizontal, vaso vertical | dedos, inclinación de la mano, sin choques |
| CAMINAR_A_ESCRITORIO | ruta por la cocina y el pasillo hasta `stop_desk` | el vaso sigue en la mano durante todo el trayecto |
| ALINEAR_EN_ESCRITORIO | igual que en la encimera* | — |
| ENTREGAR | apoya el vaso en `target_glass`, abre la mano y la retira | la cámara ve el vaso de pie sobre la mesa en el destino |

Las validaciones usan solo señales que también tendría el robot real (cámara, encoders de los dedos,
cinemática del brazo); los valores `sim_*` de los reportes son la verdad del simulador, solo informativa.

\* **Ayudas de simulación** (no existen en el robot real): la base se ancla con una restricción cuando el robot
debe estar quieto (la política no tiene modo "parado": con comando cero sigue dando pasos), y en las paradas se
desliza la base anclada a la pose exacta. Con `--no-assist` se ve lo que pasa sin esa corrección.

## Estado actual

Con la configuración por defecto la misión se completa (~118 s simulados): el vaso queda de pie a ~1.5 cm del
punto de destino. Puntos débiles conocidos, visibles con las opciones del programa:

- **Sin alineación asistida (`--no-assist`) falla AGARRAR**: la caminata llega a ~5 cm y ~2° de la parada, y
  con el robot 5 cm más lejos el brazo, más estirado, toca el canto de la encimera.
- La caminata con el vaso en L funciona gracias al control de rumbo en lazo cerrado; sin él, la política
  (entrenada con los brazos quietos y sin carga) se desvía mucho. Para el robot real convendría reentrenarla
  con el brazo en distintas posturas y con carga.

## Estructura

![Oficina simulada](docs/img/oficina.png)

| Carpeta | Contenido |
|---|---|
| `mission/` | **programa principal**: configuración, máquina de estados, caminata, entrega, visor |
| `perception/` | detección del vaso con OpenCV desde la cámara `g1/head_cam` ([README](perception/README.md)) |
| `sim/grasp.py` | agarre, levantar y brazo en L con la mano Dex3 (cinemática inversa propia) |
| `sim/` | escena de la oficina (`office.xml`, `office_g1.xml`), utilidades y demos parciales ([README](sim/README.md)) |
| `models/` | G1 de MuJoCo Menagerie (+ variante con cámara de cabeza y punto de agarre) y política de caminata |
| `Imagenes/` | fotos de la oficina real usadas como referencia |
| `AGENTS.md` | documentación técnica detallada (cámara, contratos entre módulos, paradas, validaciones) |

Demos parciales anteriores, útiles para depurar una sola parte: `python sim/view_pick.py` (agarre con arrastre
en lugar de caminata), `python perception/viewer.py` (detección en vivo), `python sim/view.py` (solo la oficina).

## Créditos y licencias

- Robot: [MuJoCo Menagerie `unitree_g1`](https://github.com/google-deepmind/mujoco_menagerie) — BSD-3-Clause.
- Política de caminata: [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) `motion.pt` — BSD-3-Clause
  (ver `models/policies/unitree_rl_gym/`).
- Simulador: [MuJoCo](https://mujoco.org).
