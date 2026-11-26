"""Summarise ``brightness_intervention.py``: how far the gain moves the scores, and what it
does to the frame, k = 0 and view AUROCs. Pairs OK and NOK units within a fold only.

    uv run python scripts/brightness_intervention_report.py --method dinomaly
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parents[1] / "outputs" / "brightness"


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="dinomaly")
    ap.add_argument("--split", default="one_class_nominal")
    ap.add_argument("--tag", default="", help="file suffix, e.g. _orig-nok_match")
    ap.add_argument("--nok-setting", default="nok_bright", help="nok_bright or nok_match")
    args = ap.parse_args()
    d = pd.read_json(OUT / f"intervention_{args.method}_{args.split}{args.tag}.jsonl", lines=True)
    d.loc[d.setting == args.nok_setting, "setting"] = "nok_bright"
    if "ok_dark" not in set(d.setting):  # a run without it: leave the OK side unchanged
        d = pd.concat([d, d[(d.setting == "orig") & (d.passage_y == 0)].assign(setting="ok_dark")])
    orig = d[d.setting == "orig"]
    print(f"orig re-score vs stored: max |diff| {np.abs(orig.score - orig.stored).max():.2e}")

    key = ["fold", "camera", "passage", "frame_index"]
    base = orig.set_index(key)
    rows = []
    for (fold, cam), g in base.groupby(["fold", "camera"]):
        dark = d[(d.setting == "ok_dark") & (d.fold == fold) & (d.camera == cam)].set_index(key).score
        bright = d[(d.setting == "nok_bright") & (d.fold == fold) & (d.camera == cam)].set_index(key).score
        ok = g[g.passage_y == 0].score
        nok_k0 = g[(g.passage_y == 1) & (g.y == 0)].score  # defective part, defect out of view
        nok_vis = g[g.y == 1].score
        gap = nok_k0.median() - ok.median()

        def views(scores: pd.Series, label: str) -> pd.Series:
            s = g.assign(score=scores.reindex(g.index).fillna(g.score))
            if label == "ok":
                s = s[s.passage_y == 0]
                return s.groupby("passage").score.mean()
            s = s[s.passage_y == 1]
            return s.groupby("passage").score.mean()

        rows.append({
            "fold": fold, "camera": cam,
            "gap_k0": gap,
            "ok_shift": (dark - ok.reindex(dark.index)).median() / gap,
            "nok_k0_shift": (bright.reindex(nok_k0.index) - nok_k0).median() / gap,
            "k0_orig": auroc(ok.values, nok_k0.values),
            "k0_ok_dark": auroc(dark.values, nok_k0.values),
            "k0_nok_bright": auroc(ok.values, bright.reindex(nok_k0.index).values),
            "vis_orig": auroc(ok.values, nok_vis.values),
            "vis_nok_bright": auroc(ok.values, bright.reindex(nok_vis.index).values),
            "passage_orig": auroc(views(ok, "ok").values, views(g.score, "nok").values),
            "passage_nok_bright": auroc(views(ok, "ok").values, views(bright, "nok").values),
        })
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\nshift columns: median score change as a share of the k=0 gap (NOK k=0 median - OK median)")
    print("k0_*: frame AUROC, OK frames vs NOK frames with the defect out of view")
    print("vis_*: frame AUROC, OK frames vs frames showing the defect")
    print("passage_*: one camera, mean-pooled score per passage, OK vs NOK\n")
    print(r.round(3).to_string(index=False))
    print("\nmean over fold x camera:")
    print(r.drop(columns=["fold", "camera"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
