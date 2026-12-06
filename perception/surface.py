"""Height of a support surface (table, counter) at a known (x, y), measured with the head depth camera.

Used to place the glass when only the (x, y) of the destination is known (z unknown).
No learned model: depth image -> 3D points (camera pose from the robot kinematics) -> robust height.

    1. back-project every depth pixel to a 3D world point;
    2. keep the points within `radius` (horizontal) of the target (x, y);
    3. drop the points that belong to the robot itself (hand / held glass / forearm): they are near the
       hand, whose pose the robot knows from its arm kinematics (`exclude_xy`). A real robot does the same
       with a "self filter";
    4. the surface height is the most populated 5 mm height bin, refined with the median of the points
       within +-1 cm of it (robust to objects or arms that stick out above the table);
    5. report how flat it is (std of the inliers) and how much of the visible area is that surface.
"""
import numpy as np

from sim.g1_scene import render_head_rgbd

BIN = 0.005          # m, histogram bin for the dominant height
INLIER = 0.010       # m, |z - z_surface| below this = on the surface
MIN_POINTS = 150


def measure_surface(perc, xy, radius=0.15, exclude_xy=(), exclude_radius=0.10, stride=2):
    """`perc` = perception.glass_perception.GlassPerception (provides the camera, renderer, model/data).
    Returns a dict: found, z (world height of the surface [m]), std, n_points, inlier_frac."""
    xy = np.asarray(xy, float)
    _, depth = render_head_rgbd(perc.m, perc.d, perc.renderer, perc.cam)
    h, w = depth.shape
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    pts = perc._pixels_to_world(uu.ravel(), vv.ravel(), depth)
    keep = np.linalg.norm(pts[:, :2] - xy, axis=1) < radius
    for e in exclude_xy:
        keep &= np.linalg.norm(pts[:, :2] - np.asarray(e, float)[:2], axis=1) > exclude_radius
    sel = pts[keep]
    out = {"found": False, "z": None, "std": None, "n_points": int(len(sel)), "inlier_frac": 0.0}
    if len(sel) < MIN_POINTS:
        return out
    z = sel[:, 2]
    edges = np.arange(z.min(), z.max() + 2 * BIN, BIN)
    counts, edges = np.histogram(z, bins=edges)
    peak = 0.5 * (edges[np.argmax(counts)] + edges[np.argmax(counts) + 1])
    near = np.abs(z - peak) < INLIER
    z0 = float(np.median(z[near]))
    inl = np.abs(z - z0) < INLIER
    out.update(found=bool(inl.sum() >= MIN_POINTS), z=round(z0, 4), std=round(float(np.std(z[inl])), 4),
               inlier_frac=round(float(inl.mean()), 3))
    return out
