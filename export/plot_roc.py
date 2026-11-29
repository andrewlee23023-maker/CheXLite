"""ROC figure for the CheXpert valid predictions: 5 per-label panels + 1 any-finding (referral) panel.

Input CSV (experiments_results/_local/valid_scores_with_labels.csv, gitignored): column `study`,
y_<label> (1/0, NaN for uncertain: dropped per label) and p_<label> for the five labels
Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion, plus y_any / p_any.

The shipped operating points are marked: per-label flag thresholds from app/model/meta.json
`flag_thresholds`, the referral point from `refer_threshold`. Predicted positive means p >= threshold
(same rule as export/final_valid.py).

    python export/plot_roc.py
    python export/plot_roc.py --csv path/to/scores.csv --out path/to/figure.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

# Best published AUROC per label on the CheXpert validation set (Irvin et al. 2019, Table 3,
# max over U-Ignore, U-Zeros, U-Ones, U-SelfTrained, U-MultiClass).
CHEXPERT_BEST = {"Atelectasis": 0.858, "Cardiomegaly": 0.854, "Consolidation": 0.939,
                 "Edema": 0.941, "Pleural Effusion": 0.936}

# Okabe-Ito palette (colorblind-safe).
C_CURVE = "#0072B2"
C_POINT = "#D55E00"
C_DIAG = "#7F7F7F"
C_NOTE = "#333333"


def panel(ax, y, p, thr, title, best=None):
    m = ~np.isnan(y)
    y = y[m].astype(int)
    p = p[m]
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    pred = p >= thr
    sens = (pred & (y == 1)).sum() / max(1, (y == 1).sum())
    spec = (~pred & (y == 0)).sum() / max(1, (y == 0).sum())

    ax.plot([0, 1], [0, 1], linestyle="--", color=C_DIAG, linewidth=1, label="chance")
    ax.plot(fpr, tpr, color=C_CURVE, linewidth=2, label=f"ROC (AUROC {auc:.3f})")
    ax.scatter([1 - spec], [sens], s=70, color=C_POINT, edgecolor="white", linewidth=1.2, zorder=5,
               label=f"shipped point: sens {sens:.2f}, spec {spec:.2f}")
    ax.set_title(f"{title}\nAUROC {auc:.3f}  (n={len(y)}, pos={int(y.sum())})", fontsize=10)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("1 - specificity (false positive rate)", fontsize=9)
    ax.set_ylabel("sensitivity (true positive rate)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.9)
    if best is not None:
        ax.text(0.97, 0.33, f"CheXpert best (valid): {best:.3f}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=C_NOTE, style="italic")
    return auc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(REPO / "experiments_results" / "_local" / "valid_scores_with_labels.csv"))
    ap.add_argument("--out", default=str(REPO / "docs" / "figures" / "roc_valid.png"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    meta = json.loads((REPO / "app" / "model" / "meta.json").read_text(encoding="utf-8"))
    flag_thr = meta["flag_thresholds"]
    refer_thr = meta["refer_threshold"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    axes = axes.ravel()
    for i, lab in enumerate(LABELS):
        panel(axes[i], df[f"y_{lab}"].to_numpy(dtype=float), df[f"p_{lab}"].to_numpy(dtype=float),
              flag_thr[lab], lab, best=CHEXPERT_BEST[lab])
    panel(axes[5], df["y_any"].to_numpy(dtype=float), df["p_any"].to_numpy(dtype=float),
          refer_thr, "Any finding (referral)")

    fig.suptitle("ChexLite on CheXpert valid: per-label and referral ROC (shipped thresholds marked)",
                 fontsize=12, y=0.995)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
