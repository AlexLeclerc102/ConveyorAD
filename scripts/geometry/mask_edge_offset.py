"""Where do the object masks' edges sit relative to the image's own edge? (Phase 8, step 3)

A uniform 1 px mask bias is worth ~20 % of focal on camera_1 (`cad_fit.py --mask-bias`).
Measure it: sample the image gradient along the outward normal of the mask contour, at
sub-pixel offsets, and find where the mean gradient magnitude peaks. A positive offset means
the true edge lies outside the mask (mask too small, dilate); negative, inside (erode).

    uv run python scripts/geometry/mask_edge_offset.py --passages 5 --step 3
"""

import argparse
import sys

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, "src")
from conveyorad.index import default_data_root, index_dataset

OFFSETS = np.arange(-4.0, 4.01, 0.25)


def frame_profile(image_path, mask_path):
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    gmag = np.hypot(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))
    m = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=len)[:, 0, :].astype(np.float64)
    if len(c) < 200:
        return None
    # outward normal from a smoothed tangent; contour pixel centres sit 0.5 px inside the edge
    k = 5
    t = np.roll(c, -k, 0) - np.roll(c, k, 0)
    n = np.c_[t[:, 1], -t[:, 0]]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    probe = c + 3 * n
    inside = m[
        np.clip(probe[:, 1].round().astype(int), 0, m.shape[0] - 1),
        np.clip(probe[:, 0].round().astype(int), 0, m.shape[1] - 1),
    ]
    n[inside == 1] *= -1  # make every normal point out of the mask
    edge = c + 0.5 * n
    prof = np.stack(
        [
            map_coordinates(gmag, [(edge + o * n)[:, 1], (edge + o * n)[:, 0]], order=1)
            for o in OFFSETS
        ],
        1,
    )
    return prof


def peak(p):
    i = int(np.argmax(p))
    if 0 < i < len(p) - 1:  # parabolic sub-sample refinement
        a, b, c = p[i - 1], p[i], p[i + 1]
        return OFFSETS[i] + 0.5 * (a - c) / (a - 2 * b + c) * (OFFSETS[1] - OFFSETS[0])
    return OFFSETS[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", type=int, default=5)
    ap.add_argument("--step", type=int, default=3)
    args = ap.parse_args()
    passages = [
        p
        for p in index_dataset(default_data_root())
        if p.label == "OK" and p.passage_type == "nominal"
    ][: args.passages]
    for cam in ("camera_0", "camera_1", "camera_2"):
        profs, per_frame = [], []
        for p in passages:
            for f in sorted(p.views[cam].frames, key=lambda f: f.frame_index)[:: args.step]:
                if not f.has_object:
                    continue
                pr = frame_profile(f.image, f.object_mask)
                if pr is None:
                    continue
                profs.append(pr)
                per_frame.append(peak(pr.mean(0)))
        allp = np.concatenate(profs)
        per_point = np.array([OFFSETS[i] for i in allp.argmax(1)])
        print(
            f"{cam}: edge offset (px, + = true edge outside the mask): mean-profile peak "
            f"{peak(allp.mean(0)):+.2f}; per frame median {np.median(per_frame):+.2f} "
            f"(IQR {np.percentile(per_frame, 25):+.2f} .. {np.percentile(per_frame, 75):+.2f}, "
            f"{len(per_frame)} frames); per contour point median {np.median(per_point):+.2f}"
        )


if __name__ == "__main__":
    main()
