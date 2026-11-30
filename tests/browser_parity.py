"""Browser-vs-training preprocessing parity on real dev films (same ONNX model, two input pipelines).

1. Reference: torchvision's eval transform from training (src/common.py build_transform), ONNX Runtime.
2. Browser: tests/parity.html runs the app's own preprocess.js (and, for comparison, the old canvas
   resize) in headless Edge and posts probabilities back to tests/parity_server.py.

    python tests/browser_parity.py ref --n 300          # writes tests/_out/parity_ref.json
    python tests/parity_server.py                       # serves the folder above the repo on 127.0.0.1:8770
    (open http://127.0.0.1:8770/chexlite-app/tests/parity.html in a browser)
    python tests/browser_parity.py compare              # writes experiments_results/browser_parity.json
Images are CheXpert (licensed) and are never written to the repo; only paths and numbers.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from chexlite_paths import main_root  # noqa: E402

MAIN = None  # set from --main / CHEXLITE_MAIN / sibling checkout in __main__
OUT = REPO / "tests" / "_out"


def ref(n, seed):
    import onnxruntime as ort
    import pandas as pd
    import yaml
    from PIL import Image
    sys.path.insert(0, str(MAIN / "src"))
    from common import build_transform
    cfg = yaml.safe_load(open(MAIN / "src" / "config.yaml"))
    meta = json.loads((REPO / "app" / "model" / "meta.json").read_text())
    assert cfg["img_size"] == meta["img_size"]
    tf = build_transform(cfg, train=False)
    sess = ort.InferenceSession(str(REPO / "app" / "model" / "chexlite.onnx"), providers=["CPUExecutionProvider"])
    dev = pd.read_csv(MAIN / "eval" / "splits" / "dev.csv")
    paths = dev[dev["Frontal/Lateral"] == "Frontal"]["Path"].sample(n=n, random_state=seed).tolist()
    probs = []
    for p in paths:
        with Image.open(MAIN / "data" / "chexpert" / p) as im:
            x = tf(im.convert("L")).numpy()[None]
        probs.append(sess.run(["probs"], {"image": x})[0][0].tolist())
    OUT.mkdir(exist_ok=True)
    (OUT / "parity_ref.json").write_text(json.dumps({"paths": paths, "probs": probs}))
    print(f"reference probabilities for {len(paths)} dev films")


def decisions(P, meta):
    thr = np.array([meta["flag_thresholds"][l] for l in meta["labels"]])
    return P >= thr, P.max(1) >= meta["refer_threshold"]


def compare():
    meta = json.loads((REPO / "app" / "model" / "meta.json").read_text())
    r = json.loads((OUT / "parity_ref.json").read_text())
    b = [x for x in (json.loads(l) for l in open(OUT / "parity_browser.jsonl")) if "path" in x]
    by = {x["path"]: x for x in b}
    paths = [p for p in r["paths"] if p in by]
    R = np.array([r["probs"][r["paths"].index(p)] for p in paths])
    fr, rr = decisions(R, meta)
    res = {"n": len(paths), "labels": meta["labels"]}
    for key in ("new", "old"):
        B = np.array([by[p][key] for p in paths])
        fb, rb = decisions(B, meta)
        d = np.abs(B - R)
        res[key] = {"mean_abs_dp": round(float(d.mean()), 5), "p95_abs_dp": round(float(np.percentile(d, 95)), 5),
                    "max_abs_dp": round(float(d.max()), 5),
                    "films_with_any_flag_change": int((fb != fr).any(1).sum()),
                    "flag_changes_per_label": dict(zip(meta["labels"], (fb != fr).sum(0).tolist())),
                    "referral_changes": int((rb != rr).sum()),
                    "refer_to_no_refer": int((rr & ~rb).sum())}
    res["new"]["label"] = "app preprocess.js (exact PIL port)"
    res["old"]["label"] = "previous canvas drawImage resize"
    out = REPO / "experiments_results" / "browser_parity.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ref", "compare"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--main", default=None, help="training checkout (default: $CHEXLITE_MAIN or ../chexlite)")
    a = ap.parse_args()
    MAIN = main_root(a.main)
    ref(a.n, a.seed) if a.cmd == "ref" else compare()
