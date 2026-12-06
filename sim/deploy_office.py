import time

import mujoco.viewer
import mujoco
import numpy as np
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
LEGGED_GYM_ROOT_DIR = str(SIM_DIR.parent.parent / "unitree_rl_gym")
import torch
import yaml


def get_gravity_orientation(quaternion):
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = np.zeros(3)

    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)

    return gravity_orientation


def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculates torques from position commands"""
    return (target_q - q) * kp + (target_dq - dq) * kd


if __name__ == "__main__":
    # get config file name from command line
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", type=str, help="config file name in the config folder")
    args = parser.parse_args()
    config_file = args.config_file
    with open(SIM_DIR / config_file, encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
        xml_path = config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)

        simulation_duration = config["simulation_duration"]
        simulation_dt = config["simulation_dt"]
        control_decimation = config["control_decimation"]

        kps = np.array(config["kps"], dtype=np.float32)
        kds = np.array(config["kds"], dtype=np.float32)

        default_angles = np.array(config["default_angles"], dtype=np.float32)

        ang_vel_scale = config["ang_vel_scale"]
        dof_pos_scale = config["dof_pos_scale"]
        dof_vel_scale = config["dof_vel_scale"]
        action_scale = config["action_scale"]
        cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)

        num_actions = config["num_actions"]
        num_obs = config["num_obs"]
        
        cmd = np.array(config["cmd_init"], dtype=np.float32)

    # define context variables
    action = np.zeros(num_actions, dtype=np.float32)
    target_dof_pos = default_angles.copy()
    obs = np.zeros(num_obs, dtype=np.float32)

    counter = 0

    # Load robot model
    m = mujoco.MjModel.from_xml_path(str(SIM_DIR / "office_g1.xml"))
    d = mujoco.MjData(m)
    m.opt.timestep = simulation_dt
    base_name = "g1/floating_base_joint"
    leg_parts = ("hip_pitch", "hip_roll", "hip_yaw",
                 "knee", "ankle_pitch", "ankle_roll")
    leg_names = [f"g1/{side}_{part}_joint"
                 for side in ("left", "right") for part in leg_parts]
    leg_joint_ids = np.array([m.joint(name).id for name in leg_names])
    leg_qpos = m.jnt_qposadr[leg_joint_ids]
    leg_qvel = m.jnt_dofadr[leg_joint_ids]
    leg_actuators = np.array([
        m.actuator(m.joint(int(joint_id)).name).id
        for joint_id in leg_joint_ids
    ])

    mujoco.mj_resetDataKeyframe(m, d, m.key("g1/stand").id)
    base = d.joint(base_name)
    base.qpos[:3] = [0.7, 3.6, 0.79]
    yaw = np.deg2rad(90)
    base.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(m, d)
    ruta = [
        np.array([1.50, 3.60]),
        d.site("stop_counter").xpos[:2].copy(),
    ]
    tramo = 0
    llegada_anunciada = False
    print("Posición inicial:", base.qpos[:3], flush=True)

    # Usar en las piernas las ganancias del controlador de Unitree.
    m.actuator_gainprm[leg_actuators, 0] = kps
    m.actuator_biasprm[leg_actuators, 1] = -kps
    m.actuator_biasprm[leg_actuators, 2] = -kds

    # load policy
    policy = torch.jit.load(policy_path)

    with mujoco.viewer.launch_passive(m, d) as viewer:
        # Close the viewer automatically after simulation_duration wall-seconds.
        start = time.time()
        while viewer.is_running() and time.time() - start < simulation_duration:
            step_start = time.time()
            d.ctrl[leg_actuators] = target_dof_pos
            # mj_step can be replaced with code that also evaluates
            # a policy and applies a control signal before stepping the physics.
            mujoco.mj_step(m, d)

            counter += 1
            if counter % control_decimation == 0:
                # Apply control signal here.

                # create observation
                qj = d.qpos[leg_qpos]
                dqj = d.qvel[leg_qvel]
                quat = d.joint(base_name).qpos[3:7]
                omega = d.joint(base_name).qvel[3:6]

                qj = (qj - default_angles) * dof_pos_scale
                dqj = dqj * dof_vel_scale
                gravity_orientation = get_gravity_orientation(quat)
                omega = omega * ang_vel_scale

                period = 0.8
                count = counter * simulation_dt
                phase = count % period / period
                sin_phase = np.sin(2 * np.pi * phase)
                cos_phase = np.cos(2 * np.pi * phase)
                obs[:3] = omega
                obs[3:6] = gravity_orientation

                x, y = base.qpos[:2]
                qw, qx, qy, qz = quat
                yaw = np.arctan2(
                    2 * (qw * qz + qx * qy),
                    1 - 2 * (qy * qy + qz * qz),
                )
                comando_actual = np.zeros(3, dtype=np.float32)

                dx, dy = ruta[tramo] - np.array([x, y])
                distancia = np.hypot(dx, dy)

                if distancia <= 0.25 and tramo == 0:
                    tramo = 1
                    print("Punto intermedio alcanzado. Ahora voy a stop_counter.", flush=True)
                    dx, dy = ruta[tramo] - np.array([x, y])
                    distancia = np.hypot(dx, dy)

                cerca_del_vaso = tramo == 1 and distancia <= 0.10
                angulo_meta = np.pi / 2 if cerca_del_vaso else np.arctan2(dy, dx)
                error = np.arctan2(np.sin(angulo_meta - yaw), np.cos(angulo_meta - yaw))

                if abs(error) > np.deg2rad(10):
                    comando_actual[2] = np.clip(1.2 * error, -0.35, 0.35)
                elif not cerca_del_vaso:
                    comando_actual[0] = np.clip(0.6 * distancia, 0.08, 0.25)
                elif not llegada_anunciada:
                    print("Llegó a stop_counter y mira hacia el norte.", flush=True)
                    llegada_anunciada = True
                obs[6:9] = comando_actual * cmd_scale

                obs[9 : 9 + num_actions] = qj
                obs[9 + num_actions : 9 + 2 * num_actions] = dqj
                obs[9 + 2 * num_actions : 9 + 3 * num_actions] = action
                obs[9 + 3 * num_actions : 9 + 3 * num_actions + 2] = [sin_phase, cos_phase]

                if counter % round(1.0 / simulation_dt) == 0:
                    print(
                        f"t={d.time:.1f}s | avance pedido={comando_actual[0]:.2f} "
                        f"| x={d.joint(base_name).qpos[0]:.2f} m | y={d.joint(base_name).qpos[1]:.2f} m",
                        flush=True,
                    )
                obs_tensor = torch.from_numpy(obs).unsqueeze(0)
                # policy inference
                action = policy(obs_tensor).detach().numpy().squeeze()
                # transform action to target_dof_pos
                target_dof_pos = action * action_scale + default_angles

            # Pick up changes to the physics state, apply perturbations, update options from GUI.
            if counter % control_decimation == 0:
                viewer.sync()

            # Rudimentary time keeping, will drift relative to wall clock.
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
                
