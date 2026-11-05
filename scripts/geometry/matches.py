"""Belt-only SIFT matches between consecutive frames, per camera, over every passage.

Writes {out}/matches_{camera}.npz with full-resolution pixel coordinates:
  p0, p1  (N, 2)   matched points in frame t and t+1
  pair    (N,)     index into the pair table
  pairs   (M, 3)   passage index, frame index t, condition index
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "src")
from conveyorad.index import CAMERAS, default_data_root, index_dataset

out = Path(sys.argv[1])
SCALE = 0.5  # SIFT at half resolution
MIN_DISP = 8.0  # px at full res: drops the static background (rails, sticker)
EXCLUDE = {"with_background_objects"}  # distractors ride the belt, above the plane

passages = [p for p in index_dataset(default_data_root()) if p.passage_type not in EXCLUDE]
conditions = sorted({p.passage_type for p in passages})
sift = cv2.SIFT_create(nfeatures=6000)
matcher = cv2.BFMatcher(cv2.NORM_L2)


def load(frame):
    im = cv2.imread(str(frame.image), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(frame.object_mask), cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    keep = cv2.dilate((mask == 0).astype(np.uint8) ^ 1, np.ones((41, 41), np.uint8)) == 0
    kp, des = sift.detectAndCompute(im, keep.astype(np.uint8) * 255)
    pts = np.array([k.pt for k in kp], np.float32) / SCALE
    return pts, des


for camera in CAMERAS:
    P0, P1, PAIR, PAIRS = [], [], [], []
    for pi, passage in enumerate(passages):
        frames = sorted(passage.views[camera].frames, key=lambda f: f.frame_index)
        prev = None
        for f in frames:
            cur = load(f)
            if prev is not None and prev[1] is not None and cur[1] is not None:
                knn = matcher.knnMatch(prev[1], cur[1], k=2)
                good = [
                    m for m, n in (x for x in knn if len(x) == 2) if m.distance < 0.75 * n.distance
                ]
                if len(good) >= 20:
                    a = prev[0][[m.queryIdx for m in good]]
                    b = cur[0][[m.trainIdx for m in good]]
                    moving = np.linalg.norm(b - a, axis=1) > MIN_DISP
                    a, b = a[moving], b[moving]
                    if len(a) >= 20:
                        P0.append(a)
                        P1.append(b)
                        PAIR.append(np.full(len(a), len(PAIRS)))
                        PAIRS.append(
                            (pi, f.frame_index - 1, conditions.index(passage.passage_type))
                        )
            prev = cur
        print(camera, pi, passage.passage_id, len(PAIRS), flush=True)
    np.savez(
        out / f"matches_{camera}.npz",
        p0=np.concatenate(P0),
        p1=np.concatenate(P1),
        pair=np.concatenate(PAIR),
        pairs=np.array(PAIRS),
        conditions=np.array(conditions),
        passages=np.array([p.key for p in passages]),
    )
    print(camera, "matches", sum(len(x) for x in P0), "pairs", len(PAIRS), flush=True)
