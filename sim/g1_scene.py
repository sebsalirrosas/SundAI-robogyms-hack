"""Helpers for the office + Unitree G1 scene (stand pose, head-camera RGB-D, pixel <-> 3D).

The models themselves are plain MJCF, usable without this file:
  sim/office_g1.xml                                     office + G1 (robot names prefixed "g1/")
  models/unitree_g1_headcam/g1_with_hands_headcam.xml   G1 with hands + camera "head_cam" on torso_link
  (generated from Menagerie by sim/tools/make_g1_headcam.py; the camera pose is defined there)

Usage (from the repo root):
    python sim/g1_scene.py            # renders RGB + depth from the head camera + self-check
    from sim.g1_scene import build_model, reset_to_stand, render_head_rgbd, pixel_to_world
"""
import os

import mujoco
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OFFICE_G1_XML = os.path.join(ROOT, "sim", "office_g1.xml")

HEAD_CAM = "g1/head_cam"          # camera name in sim/office_g1.xml ("head_cam" in the robot-only model)
CAM_W, CAM_H = 640, 480           # recommended render size (D435-like)
SPAWN_XY, SPAWN_YAW_DEG = (0.7, 3.6), 90.0   # same as frame "g1_spawn" in office_g1.xml (facing north)
STAND_HEIGHT = 0.79               # pelvis height of the Menagerie "stand" keyframe


def build_model(path=OFFICE_G1_XML):
    return mujoco.MjModel.from_xml_path(path)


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


def site_pose(m, name):
    """(xy, yaw_deg) of a floor marker site attached to the world, e.g. "stop_counter" / "stop_desk".

    Usage: reset_to_stand(m, d, *site_pose(m, "stop_counter"))
    """
    s = m.site(name)
    w, x, y, z = s.quat
    return (float(s.pos[0]), float(s.pos[1])), float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def robot_penetrations(m, d, tol=1e-3):
    """Contacts where the robot penetrates the office (floor excluded): list of (robot_geom, other_geom, depth_m)."""
    out = []
    for c in d.contact[:d.ncon]:
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        r1, r2 = b1.startswith("g1/"), b2.startswith("g1/")
        other = c.geom2 if r1 else c.geom1
        if r1 != r2 and m.geom(other).name != "floor" and c.dist < -tol:
            out.append((m.geom(c.geom1 if r1 else c.geom2).name or b1, m.geom(other).name or m.body(m.geom_bodyid[other]).name, -c.dist))
    return out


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
    # ---- stop poses: no collisions, arm reach (shoulder -> object), object in the camera image
    for stop, obj in (("stop_desk", "target_glass"), ("stop_counter", "water_glass")):
        xy, yaw = site_pose(m, stop)
        reset_to_stand(m, d, xy, yaw)
        tgt = d.body(obj).xpos.copy() if obj == "water_glass" else d.site(obj).xpos + [0, 0, 0.06]
        reach = np.linalg.norm(tgt - d.body("g1/right_shoulder_pitch_link").xpos)
        u, v, _ = world_to_pixel(tgt, m, d)
        pen = robot_penetrations(m, d)
        print(f"{stop}: xy={xy} yaw={yaw:.0f}  shoulder->{obj} {reach:.3f} m (arm ~0.48 m)  "
              f"pixel=({u:.0f},{v:.0f}) {'in view' if 0 <= u < CAM_W and 0 <= v < CAM_H else 'OUT OF VIEW'}  "
              f"penetrations={pen if pen else 'none'}")
    # head camera images at stop_counter (the robot ends this loop standing there)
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
