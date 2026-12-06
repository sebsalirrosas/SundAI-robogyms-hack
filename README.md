# SundAI Hack — a Unitree G1 brings a glass of water across the office (MuJoCo)

A **Unitree G1** humanoid with hands walks to the kitchen, **finds a glass of water with its head camera**
(OpenCV), **grasps** it, lifts it, steps back, carries it with the **arm folded in an "L"** to the desk where the
team works, **measures the desk height with the camera** and **puts the glass down**. Everything runs in a
simplified recreation of a real office, modelled from reference photos (private, not included in the repo).

![Full mission (GIF, ~5x speed)](docs/media/mission.gif)

Full video **with sound** (H.264, 2x speed, 70 s): [`docs/media/mission.mp4`](docs/media/mission.mp4). It opens
with someone at the desk calling for a drink — «¡Peter, mi coñac!», a nod to the Peruvian TV series *Al fondo hay
sitio* (synthetic voice).

## The mission in six frames

| | | |
|:-:|:-:|:-:|
| ![Detect](docs/img/mission_1_detect.png) | ![Grasp](docs/img/mission_2_grasp.png) | ![Carry](docs/img/mission_3_carry.png) |
| **1 · Detect** — the head camera finds the glass on the counter (OpenCV) | **2 · Grasp** — the Dex3 hand wraps it, by inverse kinematics | **3 · Carry** — walks across the office with the arm folded in an "L" |
| ![Measure](docs/img/mission_4_measure.png) | ![Place](docs/img/mission_5_place.png) | ![Delivered](docs/img/mission_6_delivered.png) |
| **4 · Measure** — stops and measures the desk height with the depth camera | **5 · Place** — lowers the glass slowly until it touches the desk | **6 · Delivered** — opens the hand, pulls it away and checks the glass with the camera |

The path the robot actually walked, drawn on a top view of the office (start in the kitchen, pick-up at the
counter, delivery at the desk):

![Top view of the office with the walked path](docs/img/route.png)

## Run

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1   ·   Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt

python -m mission            # full mission in the MuJoCo viewer  <- the main program
```

| Option | What it does |
|---|---|
| `--speed 2` | play faster (1 = real time) |
| `--cam` | also open the robot's camera with the glass detection |
| `--from-counter` | start standing in front of the glass (skips the first walk) |
| `--stop-after STATE` | stop after a state (e.g. `LEVANTAR`) |
| `--high-desk` | validation scene with the delivery desk raised to 0.85 m (`sim/office_g1_highdesk.xml`) |
| `--headless` | no window, console only (quick checks, ~10 s) |

In the viewer the camera follows the robot and the **current state** is shown at the top left; the console prints
a report per state and a final summary. If a state fails the mission stops there, explains why and leaves the
scene open for inspection. Close the window to quit.

Record the video yourself: `python -m mission.record` (accepts the same options; writes `docs/media/`). The intro
voice is `docs/media/intro_voice.wav`: replace it to change the voice, delete it to record without the intro.

## State machine (`mission/states.py`)

```mermaid
stateDiagram-v2
    [*] --> CAMINAR_A_ENCIMERA
    CAMINAR_A_ENCIMERA --> PARAR_EN_ENCIMERA
    PARAR_EN_ENCIMERA --> DETECTAR_VASO
    DETECTAR_VASO --> AGARRAR
    AGARRAR --> LEVANTAR
    LEVANTAR --> RETROCEDER
    RETROCEDER --> BRAZO_EN_L
    BRAZO_EN_L --> CAMINAR_A_ESCRITORIO
    CAMINAR_A_ESCRITORIO --> MEDIR_MESA
    MEDIR_MESA --> ACERCARSE_AL_ESCRITORIO
    ACERCARSE_AL_ESCRITORIO --> PARAR_EN_ESCRITORIO
    PARAR_EN_ESCRITORIO --> ENTREGAR
    ENTREGAR --> [*]
    note right of AGARRAR : a failing state -> FALLIDA (mission failed)
```

State names are in Spanish (the team's language); this table translates them.

| State | What it does | How it is validated |
|---|---|---|
| CAMINAR_A_ENCIMERA (walk to the counter) | walking policy to `stop_counter`, facing the glass | position / heading error |
| PARAR_EN_ENCIMERA (stop) | stands still where the walk ended, with the **Balance** policy (no anchor, no correction of the base) | reports the error left by the walk (~5 cm, ~3°) |
| DETECTAR_VASO (detect the glass) | head camera + OpenCV → center, radius, height, support surface | glass found and upright |
| AGARRAR (grasp) | right arm by inverse kinematics, the Dex3 hand wraps the glass | fingers stopped + the camera sees the glass between the fingers |
| LEVANTAR (lift) | lifts 6 cm | the camera sees the glass rim go up |
| RETROCEDER (step back) | walks straight back with the glass; **if the walking policy stops responding** (no progress for 2.5 s) it ends with a **warning** and the mission goes on | the glass is still in the hand (fingers) |
| BRAZO_EN_L (L pose) | elbow at 90°, forearm horizontal, glass upright — if this fails, the mission fails | fingers, hand tilt, no collisions |
| CAMINAR_A_ESCRITORIO (walk to the desk) | route through the kitchen and the corridor to ~1.2 m from the destination, facing it | the glass stays in the hand the whole way |
| MEDIR_MESA (measure the desk) | stops and **measures the desk height with the camera** (only x, y of the destination are known); raises the glass above it if needed | a flat surface is found around the destination |
| ACERCARSE_AL_ESCRITORIO (approach) | last meters to `stop_desk` | the glass stays in the hand |
| PARAR_EN_ESCRITORIO (stop) | same as at the counter | reports the error left by the walk (~10 cm, ~3°) |
| ENTREGAR (place) | re-measures the desk, lowers the glass and does the last centimeters slowly until contact (the hand stops following the command), opens the hand and pulls it away | the camera sees the glass standing on the desk at the destination |

Validations only use signals a real robot also has (camera, finger encoders, arm kinematics); the `sim_*` values in
the reports are simulator ground truth, for information only.

**No simulation aids:** the robot's base is never anchored nor moved by the simulator. The only assumption is that
the robot knows its own position (precise localization) and the positions where it has to stop. The walk leaves it
a few centimeters off each stop; the camera and the arm absorb that error.

**Standing still** uses NVIDIA's **GR00T-WholeBodyControl Balance** policy (`mission/balance.py`): no anchor, it
controls legs and waist while the arm works. The Unitree walking policy cannot stand still (with a zero command it
keeps stepping).

**Unknown height (z):** the pick-up uses the glass and counter heights measured by the detector, and the delivery
measures the desk height with the camera (`perception/surface.py`). `--high-desk` validates it by raising the desk
from 0.75 m to 0.85 m without changing anything else.

![What the head camera sees at the pick-up and at the delivery](docs/img/perception.png)

## Current status

| Variant | Result | Desk height measured / real | Glass placed: error (camera / ground truth), tilt |
|---|---|---|---|
| `python -m mission` | complete (~132 s simulated) | 0.750 / 0.750 m | 10 mm / 8 mm, 0.0° |
| `--high-desk` (desk at 0.85 m) | complete | 0.850 / 0.850 m | 14 mm / 14 mm, 0.0° |

Known limits:

- The Unitree walking policy does not track slow backward commands with the glass lifted (−0.11 m/s gives
  ~0.04 m/s and then it stalls). The retreat therefore walks straight back at a constant 0.17 m/s, and a stall is
  handled as described above.
- With the desk at 0.90 m the camera measurement is still exact, but the arm cannot place the glass that high so
  close to the body (the elbow hits the chest and the shoulder reaches its 25 N·m limit); the robot would have to
  stop further from the desk.
- Walking with the glass in the L pose works thanks to the closed-loop heading control; the policy was trained
  without arm motion or payload, so a real robot would need a policy retrained with them.

## Repository layout

![Simulated office](docs/img/oficina.png)

| Folder | Content |
|---|---|
| `mission/` | **main program**: config, state machine, walking, standing (Balance), delivery, viewer, video recorder |
| `perception/` | glass detection with OpenCV from the `g1/head_cam` camera ([README](perception/README.md)), desk height (`surface.py`) |
| `sim/grasp.py` | grasp, lift and L pose with the Dex3 hand (own inverse kinematics) |
| `sim/` | office scene (`office.xml`, `office_g1.xml`, high-desk variants), generator `sim/tools/build_parts.py`, utilities ([README](sim/README.md)) |
| `models/` | G1 from MuJoCo Menagerie (+ variant with head camera and grasp site), walking and balance policies |
| `docs/` | README images (`python docs/make_images.py` regenerates them from the simulation) and the mission video (`python -m mission.record`) |
| `AGENTS.md` | detailed technical documentation (camera, module contracts, stops, validations) |

The office is generated by `sim/tools/build_parts.py`: the kitchen counter with the glass, the high bar table, the
glass meeting room, the desk cluster with people and the column with the signs, plus context around them — window
facade with the city below, a second desk cluster, people talking by the window, the lounge with the round rug and
the cube shelf, the corridor column, the column with the fire extinguisher, the glass offices and the linear lamps.

Older partial demos, useful to debug one part: `python sim/view_pick.py` (grasp with a drag instead of walking),
`python perception/viewer.py` (live detection), `python sim/view.py` (the office only).

## Credits and licenses

- Robot: [MuJoCo Menagerie `unitree_g1`](https://github.com/google-deepmind/mujoco_menagerie) — BSD-3-Clause.
- Walking policy: [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) `motion.pt` — BSD-3-Clause
  (see `models/policies/unitree_rl_gym/`).
- Balance policy: [NVIDIA GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)
  `GR00T-WholeBodyControl-Balance.onnx` — NVIDIA Open Model License (see `models/policies/gr00t_wbc/`).
- Simulator: [MuJoCo](https://mujoco.org).
