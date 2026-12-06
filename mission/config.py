"""Every tunable of the mission in one place (units: meters, seconds, degrees).

Positions of the stops come from sites of the office model (sim/office.xml, see sim/README.md);
only the intermediate waypoints live here.
"""
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_LEG_PARTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


@dataclass(frozen=True)
class GaitConfig:
    """unitree_rl_gym G1 walking policy (values of deploy/deploy_mujoco/configs/g1.yaml)."""
    policy_path: Path = REPO_ROOT / "models" / "policies" / "unitree_rl_gym" / "motion.pt"
    leg_joints: tuple = tuple(f"g1/{side}_{part}_joint" for side in ("left", "right") for part in _LEG_PARTS)
    default_angles: tuple = (-0.1, 0.0, 0.0, 0.3, -0.2, 0.0) * 2
    kp: tuple = (100, 100, 100, 150, 40, 40) * 2
    kd: tuple = (2, 2, 2, 4, 2, 2) * 2
    decimation: int = 10                 # policy at 50 Hz with the 2 ms physics step
    action_scale: float = 0.25
    ang_vel_scale: float = 0.25
    dof_vel_scale: float = 0.05
    cmd_scale: tuple = (2.0, 2.0, 0.25)
    gait_period: float = 0.8
    min_pelvis_height: float = 0.48      # below this the robot is considered fallen


@dataclass(frozen=True)
class NavConfig:
    """Point-to-pose walking controller (tuned by the locomotion team in sim/delivery_g1.py)."""
    heading_gain: float = 1.15
    max_turn_rate: float = 0.38          # rad/s
    speed_gain: float = 0.9
    min_speed: float = 0.11              # m/s
    max_lateral_speed: float = 0.09      # m/s
    walk_heading_window: float = 28.0    # walk only if heading error is below this [deg]
    final_heading_radius: float = 0.27   # inside this radius, turn to the requested final heading [m]
    heading_tolerance: float = 11.0      # [deg]
    settle_time: float = 0.10            # [s] stay inside the tolerance before declaring arrival
    nominal_speed: float = 0.085         # [m/s] used for the timeout: 8 s + distance / nominal_speed
    timeout_margin: float = 8.0
    guard_period: float = 0.2            # [s] how often the "glass still in hand" guard is checked
    log_period: float = 2.0              # [s]


@dataclass(frozen=True)
class MissionConfig:
    spawn_site: str = "robot_spawn"
    kitchen_waypoint: tuple = (1.50, 3.60)          # in front of the counter, before turning north
    kitchen_waypoint_tolerance: float = 0.20
    counter_site: str = "stop_counter"              # grasp pose (faces the glass)
    counter_tolerance: float = 0.055
    back_site: str = "stop_counter_back"            # retreat before folding the arm (>= 0.20 m needed)
    back_extra: float = 0.10                        # walk 10 cm further than the site (margin for the L)
    back_tolerance: float = 0.045
    back_max_speed: float = 0.17
    back_min_speed: float = 0.17                    # constant speed back: slower commands are not tracked with the
                                                    # glass lifted (measured: -0.11 m/s -> ~0.04 m/s, then stalls)
    back_stall_time: float = 2.5                    # [s] no progress -> the walking policy stopped responding: go on
                                                    # with BRAZO_EN_L (it fails there if the arm cannot fold)
    route_to_desk: tuple = (                        # west of the bar table, out of the kitchen, corridor, desk
        ("pasillo de la cocina", (0.65, 3.65)),
        ("salida de la cocina", (0.65, -0.75)),
        ("pasillo sur", (-4.8, -2.0)),
        ("este del escritorio", (-5.7, -4.8)),         # last point = viewpoint: ~1.2 m from the destination
    )
    waypoint_tolerance: float = 0.22
    desk_view_tolerance: float = 0.15               # last route point: stop there facing the destination to measure it
    desk_carry_clearance: float = 0.05              # glass bottom above the MEASURED desk height on the final approach [m]
    carry_max_speed: float = 0.24
    desk_site: str = "stop_desk"                    # delivery pose (between two seated people, faces west)
    desk_tolerance: float = 0.085
    desk_max_speed: float = 0.18
    target_site: str = "target_glass"               # where the glass must end up
    assisted_alignment: bool = True                 # SIMULATION AID: slide the anchored base to the exact stop pose
    stand_mode: str = "balance"                     # standing still: "balance" = GR00T-WBC Balance policy (no anchor)
                                                    #                 "anchor"  = SIMULATION AID (weld the pelvis)
    stand_settle: float = 1.0                       # [s] let the balance policy settle before using the arm
    place_clearance: float = 0.015                  # glass bottom above the desk when the hand opens [m]
    place_xy_tolerance: float = 0.05                # delivered glass vs target (detector) [m]
    place_surface_tolerance: float = 0.015          # detected support surface vs desk height [m]
    gait: GaitConfig = field(default_factory=GaitConfig)
    nav: NavConfig = field(default_factory=NavConfig)
