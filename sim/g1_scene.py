"""Office scene + Unitree G1 (with Dex3 hands) + head camera "g1/head_cam".

The Menagerie model (models/mujoco_menagerie/unitree_g1/g1_with_hands.xml) has NO head
camera, so we add one here with MjSpec (the downloaded files are left untouched).

Usage (from the project root):
    .venv/Scripts/python.exe sim/g1_scene.py            # renders RGB + depth from the head camera
    from sim.g1_scene import build_model, reset_to_stand, render_head_rgbd, pixel_to_world
"""
import os

import mujoco
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OFFICE_XML = os.path.join(ROOT, "sim", "office.xml")
G1_XML = os.path.join(ROOT, "models", "mujoco_menagerie", "unitree_g1", "g1_with_hands.xml")

PREFIX = "g1/"                    # every robot element is renamed "g1/<name>"
HEAD_CAM = "g1/head_cam"          # full camera name in the compiled model
HEAD_CAM_SPEC = dict(             # pose in the torso_link frame (x forward, y left, z up)
    name="head_cam",
    pos=[0.09, 0.0, 0.40],        # 1 cm in front of the face (head mesh: x <= 0.078, z 0.281..0.487)
    xyaxes=[0, -1, 0, 0.643, 0, 0.766],  # looks forward, pitched 40 deg down
    fovy=58.0,                    # vertical FOV in degrees (~ RealSense D435 depth)
)
CAM_W, CAM_H = 640, 480           # recommended render size (D435-like)
SPAWN_XY, SPAWN_YAW_DEG = (0.7, 3.6), 90.0   # site "robot_spawn" in the kitchen, facing north (+y)
STAND_HEIGHT = 0.79               # pelvis height of the Menagerie "stand" keyframe


def build_spec(spawn_xy=SPAWN_XY, yaw_deg=SPAWN_YAW_DEG):
    spec = mujoco.MjSpec.from_file(OFFICE_XML)
    robot = mujoco.MjSpec.from_file(G1_XML)
    robot.body("torso_link").add_camera(**HEAD_CAM_SPEC)
    frame = spec.worldbody.add_frame(pos=[spawn_xy[0], spawn_xy[1], 0.0], euler=[0, 0, yaw_deg])
    frame.attach_body(robot.body("pelvis"), PREFIX, "")
    return spec


def build_model(**kw):
    return build_spec(**kw).compile()


def reset_to_stand(m, d, xy=SPAWN_XY, yaw_deg=SPAWN_YAW_DEG):
    """Stand pose from the keyframe 'g1/stand', but with the base placed at (xy, yaw).

    The merged keyframe stores the base at the world origin facing +x, so we override it.
    """
    mujoco.mj_resetDataKeyframe(m, d, m.key("g1/stand").id)
    adr = m.jnt_qposadr[m.joint("g1/floating_base_joint").id]
    yaw = np.radians(yaw_deg)
    d.qpos[adr:adr + 3] = [xy[0], xy[1], STAND_HEIGHT]
    d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(m, d)


def camera_intrinsics(m, cam=HEAD_CAM, width=CAM_W, height=CAM_H):
    """OpenCV-style K (pixel centers at integer coordinates). MuJoCo pixels are square."""
    fovy = m.cam_fovy[m.camera(cam).id]
    fy = 0.5 * height / np.tan(np.radians(fovy) / 2)
    return np.array([[fy, 0, width / 2 - 0.5], [0, fy, height / 2 - 0.5], [0, 0, 1.0]])


def perception_scene_option():
    """What the robot's camera 'sees': geom groups 0-2 (office geoms 0/1, G1 visual meshes 2).
    Hides ALL sites (task markers 'glass_spawn', 'target_glass', 'robot_spawn' are sites and
    would leak colored discs into the image), G1 collision geoms (group 3) and ceilings (4)."""
    opt = mujoco.MjvOption()
    for g in range(6):
        opt.geomgroup[g] = 1 if g in (0, 1, 2) else 0
        opt.sitegroup[g] = 0
    return opt


def render_head_rgbd(m, d, renderer=None, cam=HEAD_CAM):
    """Returns (rgb uint8 HxWx3, depth float32 HxW in meters along the optical axis)."""
    r = renderer or mujoco.Renderer(m, CAM_H, CAM_W)
    opt = perception_scene_option()
    r.disable_depth_rendering()
    r.update_scene(d, camera=cam, scene_option=opt)
    rgb = r.render().copy()
    r.enable_depth_rendering()
    r.update_scene(d, camera=cam, scene_option=opt)
    depth = r.render().copy()
    r.disable_depth_rendering()
    return rgb, depth


def pixel_to_world(u, v, depth, m, d, cam=HEAD_CAM, K=None):
    """Back-projects pixel (u=column, v=row) with depth [m] to world coordinates."""
    K = camera_intrinsics(m, cam) if K is None else K
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    p_mj = np.array([x, -y, -depth])          # OpenCV (x right, y down, z fwd) -> MuJoCo cam (x right, y up, -z fwd)
    c = d.cam(cam)
    return c.xpos + c.xmat.reshape(3, 3) @ p_mj


def world_to_pixel(p, m, d, cam=HEAD_CAM, K=None):
    """Projects a world point to (u, v, depth). Inverse of pixel_to_world."""
    K = camera_intrinsics(m, cam) if K is None else K
    c = d.cam(cam)
    p_mj = c.xmat.reshape(3, 3).T @ (np.asarray(p) - c.xpos)
    z = -p_mj[2]
    return K[0, 0] * p_mj[0] / z + K[0, 2], K[1, 1] * (-p_mj[1]) / z + K[1, 2], z


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(ROOT, "sim", "tools"))
    from pngio import write_png

    m = build_model()
    d = mujoco.MjData(m)
    # stand in front of the glass (counter front edge at y = 4.38), facing north
    reset_to_stand(m, d, xy=(1.60, 4.00), yaw_deg=90)
    rgb, depth = render_head_rgbd(m, d)
    out = os.path.join(ROOT, "sim", "renders")
    write_png(os.path.join(out, "g1_head_cam_rgb.png"), rgb)
    dv = np.clip(depth, 0, 3.0) / 3.0
    write_png(os.path.join(out, "g1_head_cam_depth.png"), (255 * (1 - dv)).astype(np.uint8))
    print("head_cam world pos:", np.round(d.cam(HEAD_CAM).xpos, 3))
    print("K =\n", np.round(camera_intrinsics(m), 2))
    # self-check: project the true glass center, read depth there, back-project
    g = d.body("water_glass").xpos
    u, v, z = world_to_pixel(g, m, d)
    zr = depth[int(round(v)), int(round(u))]
    p = pixel_to_world(u, v, zr, m, d)
    print(f"glass true {np.round(g, 3)} -> pixel ({u:.1f}, {v:.1f}) depth true {z:.3f} rendered {zr:.3f}"
          f" -> back-projected {np.round(p, 3)}  offset {np.linalg.norm(p - g) * 1000:.1f} mm"
          " (expected ~40 mm: depth hits the glass FRONT surface, radius 36 mm, not its center)")
