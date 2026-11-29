"""Evaluate the SHIPPED ONNX model (app/model/chexlite.onnx) on a split, with the app's preprocessing.

Anyone can run this: it needs only this repo, the CheXpert data and eval/splits from the training
checkout (see chexlite_paths.py), not the PyTorch checkpoint. Images go through the same steps as the
browser (app/preprocess.js, a byte-exact port of PIL): convert("L"), PIL BILINEAR resize to img_size,
replicate to 3 channels, /255, ImageNet normalisation. Probabilities come from the "probs" output
(the CAM and input-gate outputs are not used here).

The frozen eval helpers (eval/evaluate.py) are reused unmodified: only their predict() step is replaced
by the ONNX run. Metrics and JSON keys match export/final_valid.py, so the two outputs can be diffed.

    python export/onnx_eval.py --split dev                 # -> experiments_results/onnx_dev.json
    python export/onnx_eval.py --split valid               # human-approved only; appended to experiments/valid_runs.log

Options: --onnx PATH (default app/model/chexlite.onnx), --main PATH (training checkout), --out PATH.
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from chexlite_paths import main_root  # noqa: E402

APP_MODEL = REPO / "app" / "model"


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def op_point(y, s, t):
    """Same as export/final_valid.py op_point (copied, not imported: that module runs at import)."""
    pred = s >= t
    tp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 1)).sum())
    tn, fp = int((~pred & (y == 0)).sum()), int((pred & (y == 0)).sum())
    n = len(y)
    return {"threshold": round(float(t), 4), "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": round(tp / max(1, tp + fn), 4), "sensitivity_ci95": wilson(tp, tp + fn),
            "specificity": round(tn / max(1, tn + fp), 4), "specificity_ci95": wilson(tn, tn + fp),
            "referral_rate": round((tp + fp) / n, 4), "missed_per_1000": round(1000 * fn / n, 1)}


def load_meta():
    return json.loads((APP_MODEL / "meta.json").read_text())


def preprocess(path, meta):
    """Browser-identical preprocessing (see app/preprocess.js imageToInput)."""
    s = meta["img_size"]
    with Image.open(path) as im:
        L = im.convert("L").resize((s, s), Image.BILINEAR)
    x = np.asarray(L, dtype=np.float32) / np.float32(255.0)
    x = np.stack([x, x, x])                                   # grayscale -> 3 channels
    mean = np.array(meta["mean"], np.float32)[:, None, None]
    std = np.array(meta["std"], np.float32)[:, None, None]
    return ((x - mean) / std)[None].astype(np.float32)


def onnx_predict(split_csv, onnx_path, meta, data_root):
    """Probabilities for every row of a split CSV: DataFrame with Path + one column per label."""
    labels = meta["labels"]
    df = pd.read_csv(split_csv)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rows = np.zeros((len(df), len(labels)), np.float32)
    for i, p in enumerate(df["Path"].tolist()):
        rows[i] = sess.run(["probs"], {"image": preprocess(data_root / p, meta)})[0][0]
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(df)} images", file=sys.stderr)
    out = pd.DataFrame(rows, columns=labels)
    out.insert(0, "Path", df["Path"].values)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "valid"], required=True)
    ap.add_argument("--onnx", default=str(APP_MODEL / "chexlite.onnx"))
    ap.add_argument("--main", default=None, help="training checkout (default: $CHEXLITE_MAIN, this repo's data/, or ../chexlite)")
    ap.add_argument("--out", default=None, help="output JSON (default: experiments_results/onnx_<split>.json)")
    a = ap.parse_args()

    MAIN = main_root(a.main)
    sys.path.insert(0, str(MAIN / "eval"))
    import evaluate as E  # noqa: E402  (frozen evaluation helpers, unmodified)

    meta = load_meta()
    assert E.CFG["labels"] == meta["labels"], "label order differs from app/model/meta.json"
    data_root = Path(os.environ.get("CHEXPERT_ROOT", E.CFG["data_root"]))
    if not data_root.is_absolute():
        data_root = MAIN / data_root

    if a.split == "valid":
        print("WARNING: valid is the out-of-sample test set, meant to be scored rarely and only with the "
              "human's approval. This run is logged in experiments/valid_runs.log.", file=sys.stderr)
        with open(REPO / "experiments" / "valid_runs.log", "a") as f:
            f.write(f"{dt.datetime.now().isoformat()} onnx_eval.py split=valid onnx={Path(a.onnx).name} "
                    f"thresholds={meta.get('threshold_source')}\n")

    # Replace only the PyTorch predict step; study aggregation and metrics stay in the frozen evaluate.py.
    E.predict = lambda split_csv: onnx_predict(split_csv, a.onnx, meta, data_root)
    t = E.study_table(a.split)
    pl = E.per_label_auroc(t)
    y, s = E.any_finding(t)
    keep = ~np.isnan(y.astype(float))   # same rule as final_valid.py
    y, s = y[keep].astype(int), s[keep]

    flags = {}
    for lab in E.LABELS:
        yl, pl_ = t[f"y_{lab}"].to_numpy(), t[f"p_{lab}"].to_numpy()
        m = ~np.isnan(yl)
        flags[lab] = {"n_pos": int(yl[m].sum()), **op_point(yl[m].astype(int), pl_[m], meta["flag_thresholds"][lab])}

    res = {
        "split": a.split, "n_studies": int(len(t)), "n_any_finding_scored": int(keep.sum()),
        "prevalence_any": round(float(y.mean()), 4),
        "mean_auroc_5": round(float(np.nanmean(list(pl.values()))), 4),
        "mean_auroc_ci95": [round(x, 4) for x in E.bootstrap_mean_auroc(t, E.CFG["bootstrap"][a.split], E.CFG["bootstrap"]["seed"])],
        "per_label_auroc": {k: round(v, 4) for k, v in pl.items()},
        "referral_shipped_threshold_from_dev": op_point(y, s, meta["refer_threshold"]),
        f"referral_in_sample_{a.split}_95": op_point(y, s, E.threshold_at_sensitivity(y, s, E.CFG["target_sensitivity"])),
        "flags_shipped_thresholds_from_dev": flags,
        "model": {"arch": meta["arch"], "onnx_mb": round(Path(a.onnx).stat().st_size / 1e6, 1),
                  "runtime": f"onnxruntime {ort.__version__} CPU"},
    }
    out = Path(a.out) if a.out else REPO / "experiments_results" / f"onnx_{a.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
