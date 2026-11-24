"""Three cameras in one frame, from the per-camera CAD fits at fixed focals (Phase 8, step 3).

Each `cad_fit.py` run gives a camera's extrinsics in its *own* belt frame and the part's pose
per passage in that frame. The part is the same at the same frame index, so the in-plane
similarity between belt frames follows from the poses: rotation from the yaw differences
(mod pi, the housing is near-symmetric under a half turn), scale and translation from the
positions. Composing gives every camera in camera_1's belt frame (z up, mm).

    uv run python scripts/geometry/calibrate.py outputs/geometry \
        --focals camera_0=7270 camera_1=4650 camera_2=7270 --tag _b0
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from cad_fit import Camera
from pose_consistency import poses_at_ref

from conveyorad.index import default_data_root, index_dataset


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def belt_transform(src, dst, scale):
    """dst ~ s Rz(theta) src + t in the plane; theta from yaws, s and t from positions."""
    d = (dst[:, 2] - src[:, 2]) % np.pi
    theta = np.angle(np.exp(2j * d).mean()) / 2  # circular mean mod pi
    yaw_res = (d - theta + np.pi / 2) % np.pi - np.pi / 2
    a = src[:, :2] @ rz(theta)[:2, :2].T
    A, B = a - a.mean(0), dst[:, :2] - dst[:, :2].mean(0)
    s = float((A * B).sum() / (A**2).sum()) if scale else 1.0
    t = dst[:, :2].mean(0) - s * a.mean(0)
    pos_res = B - s * A
    return (
        theta,
        s,
        t,
        float(np.sqrt((pos_res**2).sum(1).mean())),
        float(np.degrees(np.sqrt((yaw_res**2).mean()))),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--focals", nargs="+", required=True, metavar="CAM=F")
    ap.add_argument("--ref", default="camera_1")
    ap.add_argument(
        "--scale-free",
        nargs="*",
        default=["camera_2"],
        help="cameras whose belt-frame scale is fitted (camera_2: pitch-based)",
    )
    ap.add_argument("--tag", default="_b0")
    ap.add_argument("--passages", type=int, default=5)
    ap.add_argument("--step", type=int, default=3)
    args = ap.parse_args()
    focals = {k: float(v) for k, v in (s.split("=") for s in args.focals)}
    passages = [
        p
        for p in index_dataset(default_data_root())
        if p.label == "OK" and p.passage_type == "nominal"
    ][: args.passages]
    poses = {
        c: poses_at_ref(args.out, c, f, args.tag, passages, args.step) for c, f in focals.items()
    }
    ref = poses[args.ref]
    calib = {
        "frame": f"{args.ref} belt frame: z up from the belt, y along travel, mm",
        "focals_px": focals,
        "cameras": {},
    }
    for cam, f in focals.items():
        c = Camera(args.out, cam, f)
        if cam == args.ref:
            theta, s, t, prms, yrms = 0.0, 1.0, np.zeros(2), 0.0, 0.0
        else:
            keys = sorted(set(ref) & set(poses[cam]))
            src = np.array([poses[cam][k] for k in keys])
            dst = np.array([ref[k] for k in keys])
            theta, s, t, prms, yrms = belt_transform(src, dst, cam in args.scale_free)
        # X_ref = s Rz X_cam_frame + T  ->  X_camera = R Rz^T (X_ref - T) / s + t_cam
        T = np.r_[t, 0.0]
        R = c.R @ rz(theta).T
        tc = s * c.t - R @ T  # camera coords scaled by s: metric in the reference frame
        centre = s * rz(theta) @ c.centre + T
        view = R.T @ [0, 0, 1.0]
        tilt = float(np.degrees(np.arccos(-view[2])))
        calib["cameras"][cam] = {
            "K": c.K.tolist(),
            "R": R.tolist(),
            "t": tc.tolist(),
            "centre_mm": centre.tolist(),
            "belt_frame_rotation_deg": float(np.degrees(theta)),
            "belt_frame_scale": s,
            "pose_residual_mm": prms,
            "yaw_residual_deg": yrms,
        }
        print(
            f"{cam} f={f:.0f}: centre ({centre[0]:7.1f}, {centre[1]:7.1f}, {centre[2]:6.1f}) mm, "
            f"tilt from vertical {tilt:5.1f} deg | belt frame rot {np.degrees(theta):+6.2f} deg, "
            f"scale {s:.3f}, residual {prms:.2f} mm / {yrms:.2f} deg"
        )
    cs = {k: np.array(v["centre_mm"]) for k, v in calib["cameras"].items()}
    for a, b in (("camera_0", "camera_1"), ("camera_1", "camera_2"), ("camera_0", "camera_2")):
        if a in cs and b in cs:
            print(f"  |{a} - {b}| = {np.linalg.norm(cs[a] - cs[b]):.0f} mm")
    path = args.out / "calibration.json"
    json.dump(calib, open(path, "w"), indent=2)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
