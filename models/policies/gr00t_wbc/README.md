# NVIDIA GR00T-WholeBodyControl — lower-body policies for the Unitree G1

Copied unchanged from <https://github.com/NVlabs/GR00T-WholeBodyControl>
(`decoupled_wbc/sim2mujoco/resources/robots/g1/policy/` and `g1_gear_wbc.yaml`).

| File | Use in this project |
|---|---|
| `GR00T-WholeBodyControl-Balance.onnx` | standing still without anchor (`mission/balance.py`) |
| `GR00T-WholeBodyControl-Walk.onnx` | not used yet (velocity-command walking of the same family) |
| `g1_gear_wbc.yaml` | reference config: PD gains, default pose, observation scales |
| `NVIDIA Open Model License` | license of the weights (the repository code is Apache 2.0) |

Interface (see `mission/balance.py`): 86 observations x 6 history steps -> 15 position targets
(12 legs + 3 waist), 50 Hz; the arms stay free for the IK.
