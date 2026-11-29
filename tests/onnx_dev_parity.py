"""Study-level dev parity: the shipped ONNX vs the PyTorch checkpoint it was exported from.

Inputs:
  experiments_results/onnx_dev.json   from: python export/onnx_eval.py --split dev
  <checkpoint dev predictions csv>    from: python src/predict.py --csv eval/splits/dev.csv --out preds.csv
                                            --ckpt checkpoints/final.pt   (run in the training checkout)
Writes experiments_results/onnx_dev_parity.json (aggregates only). Dev split only.

    python tests/onnx_dev_parity.py preds.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "export"))
from chexlite_paths import main_root  # noqa: E402

MAIN = main_root()
sys.path.insert(0, str(MAIN / "eval"))
import evaluate as E  # noqa: E402  (frozen evaluation helpers, unmodified)
import onnx_eval as O  # noqa: E402


def main():
    ck = pd.read_csv(sys.argv[1])
    E.predict = lambda split_csv: ck
    t = E.study_table("dev")
    pl = E.per_label_auroc(t)
    y, s = E.any_finding(t)
    meta = json.loads((REPO / "app" / "model" / "meta.json").read_text())
    ref = O.op_point(y.astype(int), s, meta["refer_threshold"])
    ox = json.loads((REPO / "experiments_results" / "onnx_dev.json").read_text())
    keys = ("tp", "fn", "tn", "fp")
    res = {
        "split": "dev",
        "note": "Study-level comparison of the shipped ONNX (export/onnx_eval.py) with the PyTorch checkpoint "
                "final.pt (src/predict.py) on the dev split. Aggregates only.",
        "mean_auroc_5": {"onnx": ox["mean_auroc_5"], "checkpoint": round(float(np.nanmean(list(pl.values()))), 4)},
        "per_label_auroc": {k: {"onnx": ox["per_label_auroc"][k], "checkpoint": round(v, 4)} for k, v in pl.items()},
        "referral_counts_tp_fn_tn_fp": {"onnx": [ox["referral_shipped_threshold_from_dev"][k] for k in keys],
                                        "checkpoint": [ref[k] for k in keys]},
    }
    out = REPO / "experiments_results" / "onnx_dev_parity.json"
    out.write_text(json.dumps(res, indent=2) + "\n", newline="\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
