"""SundAI hackathon: a Unitree G1 carries a glass of water from the kitchen counter to a desk (MuJoCo).

Run:  python -m mission            (see README.md at the repo root)

Modules:
    config        every tunable (stops, waypoints, tolerances, policy gains)
    runtime       physics loop, leg modes (walking policy / standing still), viewer overlay
    locomotion    walk-to-pose controller on top of the unitree_rl_gym policy
    manipulation  carry guard and glass delivery (on top of sim/grasp.py)
    states        mission state machine
    app           command-line entry point
"""
