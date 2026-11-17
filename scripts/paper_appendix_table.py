"""Write the paper's appendix table of per-camera results from ``scripts/cv_summary.py``.

    uv run python scripts/paper_appendix_table.py > paper/sections/appendix_percamera.tex

One row per method x split x camera, Phase 1, cross-validated view AUROC with its interval
and the four folds, for the method's own frame score and for object-top1.
"""

from __future__ import annotations

import subprocess
import sys

NAMES = {
    "dinomaly": "Dinomaly",
    "efficientad": "EfficientAD",
    "patchcore": "PatchCore",
    "supersimplenet": "SuperSimpleNet",
}
SPLITS = {
    "one_class_nominal": "oc\\_nominal",
    "one_class_all_conditions": "oc\\_all",
    "supervised_nominal": "sup\\_nominal",
    "supervised_all": "sup\\_all",
}


def main() -> int:
    out = subprocess.run(
        [sys.executable, "scripts/cv_summary.py"], capture_output=True, text=True, check=True
    ).stdout
    cells: dict[tuple[str, str, str], dict[str, tuple[str, str]]] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 9 or not parts[2].startswith("per-camera"):
            continue
        method, split, run, _, auroc, _, folds = parts[:7]
        score = "top1" if "object-top1" in run else "own"
        camera = run.split("/")[-1].replace("camera_", "")
        cells.setdefault((method, split, camera), {})[score] = (auroc, folds.replace(" / ", "/"))
    rows = []
    for method in NAMES:
        for split in SPLITS:
            for camera in "012":
                c = cells.get((method, split, camera))
                if not c:
                    continue
                own, top = c.get("own", ("--", "--")), c.get("top1", ("--", "--"))
                rows.append(
                    f"{NAMES[method]} & \\cls{{{SPLITS[split]}}} & {camera} & {own[0]} & "
                    f"{own[1]} & {top[0]} & {top[1]} \\\\"
                )
    print(r"""\begin{table*}[t]
\centering\scriptsize
\caption{Per-camera protocol, Phase~1, cross-validated view AUROC with its 95\,\% interval,
and the AUROC of each of the four folds, for the method's own frame score and for
object-top1. The pooled value can exceed every fold's own (\cref{sec:protocol-metrics}).}
\label{tab:appendix-percamera}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llclclc}
\toprule
 & & & \multicolumn{2}{c}{own score} & \multicolumn{2}{c}{object-top1} \\
method & split & cam & view AUROC & folds & view AUROC & folds \\
\midrule""")
    print("\n".join(rows))
    print(r"""\bottomrule
\end{tabular}
\end{table*}""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
