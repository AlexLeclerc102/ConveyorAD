"""Cross-camera consistency of the per-camera CAD poses (Phase 8, step 3).

The three cameras see the same part at the same frame index. Each `cad_fit.py` run gives,
per passage, the part's pose (x, y, yaw) in that camera's own belt frame. If the focals are
right, one in-plane similarity per camera (rotation, translation; scale too, since camera_2's
scale comes from the weak pitch registration) maps its poses onto camera_1's for *every*
passage. The residual of that fit, as a function of the focals, is a test that does not
care about a uniform mask-edge bias.

    uv run python scripts/geometry/pose_consistency.py outputs/geometry --ref-focals 4000 4700 5500
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from cad_fit import Camera, displacements, load_masks

from conveyorad.index import default_data_root, index_dataset

T_REF = 45  # a frame index every camera sees the part at, in the nominal passages


def poses_at_ref(out, cam, f, tag, passages, step):
    """{passage key: (x, y, yaw)} at frame T_REF, in the camera's belt frame (mm, rad)."""
    path = out / f"cadfit_{cam}_{int(f)}{tag}.json"
    if not path.exists():
        return None
    res = json.load(open(path))
    c = Camera(out, cam, f)
    got = {}
    for p in passages:
        if p.key not in res["poses"]:
            continue
        x, y0, yaw = res["poses"][p.key]
        disp = displacements(out, cam, p.key, c.mm_per_affine_y, c.H_aff)
        lo = min(i for i, _ in load_masks(p.views[cam], step))
        med = np.median(list(disp.values()))
        travel = sum(disp.get(t, med) for t in range(min(lo, T_REF), max(lo, T_REF)))
        got[p.key] = (x, y0 + np.sign(T_REF - lo) * travel, yaw)
    return got


def fit_similarity(src, dst, scale):
    """Least-squares dst ~ s R src + t (2-D), both mirror signs; returns rms mm, yaw rms deg."""
    best = None
    for mirror in (1.0, -1.0):
        a = src[:, :2] * [mirror, 1.0]
        ma, mb = a.mean(0), dst[:, :2].mean(0)
        A, B = a - ma, dst[:, :2] - mb
        U, S, Vt = np.linalg.svd(B.T @ A)
        D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt
        s = (S * np.diag(D)).sum() / (A**2).sum() if scale else 1.0
        r = B - s * A @ R.T
        rms = float(np.sqrt((r**2).sum(1).mean()))
        theta = np.arctan2(R[1, 0], R[0, 0])
        # yaw: the housing is ~symmetric under a half turn, so compare mod pi
        dyaw = (dst[:, 2] - (mirror * src[:, 2] + theta)) % np.pi
        dyaw = (dyaw - np.median(dyaw) + np.pi / 2) % np.pi - np.pi / 2
        yaw_rms = float(np.degrees(np.sqrt((dyaw**2).mean())))
        if best is None or rms < best[0]:
            best = (rms, yaw_rms, s, np.degrees(theta), mirror)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--ref", default="camera_1")
    ap.add_argument("--ref-focals", type=float, nargs="+", required=True)
    ap.add_argument(
        "--other",
        nargs=2,
        action="append",
        metavar=("CAMERA", "FOCAL"),
        default=None,
        help="camera and focal to compare against the reference",
    )
    ap.add_argument("--tag", default="")
    ap.add_argument("--passages", type=int, default=5)
    ap.add_argument("--step", type=int, default=3)
    args = ap.parse_args()
    others = args.other or [("camera_0", "7200"), ("camera_2", "7200")]
    passages = [
        p
        for p in index_dataset(default_data_root())
        if p.label == "OK" and p.passage_type == "nominal"
    ][: args.passages]
    other_poses = {}
    for cam, f in others:
        other_poses[cam] = poses_at_ref(args.out, cam, float(f), args.tag, passages, args.step)
        assert other_poses[cam] is not None, f"no fit for {cam} at {f}{args.tag}"
    for f_ref, (cam, f) in itertools.product(args.ref_focals, others):
        ref = poses_at_ref(args.out, args.ref, f_ref, args.tag, passages, args.step)
        if ref is None:
            print(f"{args.ref} f={f_ref:.0f}: no fit file")
            continue
        keys = sorted(set(ref) & set(other_poses[cam]))
        src = np.array([other_poses[cam][k] for k in keys])
        dst = np.array([ref[k] for k in keys])
        for scale in (False, True):
            rms, yrms, s, th, mi = fit_similarity(src, dst, scale)
            print(
                f"{args.ref} f={f_ref:6.0f} <- {cam} f={float(f):6.0f} "
                f"{'similarity' if scale else 'rigid     '}: pos rms {rms:5.2f} mm, "
                f"yaw rms {yrms:5.2f} deg (s {s:.3f}, rot {th:+7.2f} deg, mirror {mi:+.0f}; "
                f"{len(keys)} passages)"
            )


if __name__ == "__main__":
    main()
