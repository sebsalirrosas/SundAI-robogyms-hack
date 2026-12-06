"""Opens the office scene in the interactive MuJoCo viewer.

Run from the project root:  .venv/Scripts/python.exe sim/view.py
Viewer tips: double-click a body to select it, Ctrl+right-drag to push it;
"Rendering > Geom groups": group 2 = task markers, group 4 = ceilings.
"""
import os
import sys

import mujoco
import mujoco.viewer

here = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "office.xml")
model = mujoco.MjModel.from_xml_path(path)
data = mujoco.MjData(model)
mujoco.viewer.launch(model, data)
