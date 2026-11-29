"""Input gate: is this a frontal chest X-ray the classifier was built for?

An external review found that a solid blue rectangle and a lateral film both got confident referrals.
This adds two small heads on the classifier's own pooled features (the 960-d global average pool,
`/ReduceMean_output_0`) and bakes them into app/model/chexlite.onnx as extra outputs:

  gate_logit  logistic "standard frontal CXR vs anything else". Positives: frontal films from the
              classifier's TRAINING split. Negatives: lateral films (training split), the same frontal
              films flipped upside down, rotated 90 degrees or with inverted gray levels, and synthetic
              non-X-ray images (flat fields, gradients, noise, stripes, text).
  ood         squared Mahalanobis distance to frontal training films in the top-64 PCA space, for
              inputs unlike anything above (photos, other body parts).

Only the Frontal/Lateral column of the split files is read (image metadata, never finding labels).
Thresholds are set on DEV frontal films (see the comment in main) and written to app/model/meta.json.
Classifier probabilities are unchanged (checked below).

    python export/input_gate.py [--main PATH] [--ood-dir app/_local/ood]   # extra eval-only images
The training checkout is --main, else $CHEXLITE_MAIN, else the sibling ../chexlite (see chexlite_paths).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import TensorProto, helper, numpy_helper
from PIL import Image, ImageDraw, ImageOps

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from chexlite_paths import main_root  # noqa: E402

MAIN = None  # set in main() from --main / CHEXLITE_MAIN / sibling checkout
APP = REPO / "app" / "model"
FEAT = "/ReduceMean_output_0"
K_PCA = 64


def base_model():
    """The shipped classifier without any previously added gate (so the script can be re-run)."""
    m = onnx.load(str(APP / "chexlite.onnx"))
    g = m.graph
    gate = lambda name: name.startswith(("gate_", "ood")) or name == "flat1"   # flat1: name used by the first version
    keep = [n for n in g.node if not any(gate(o) for o in n.output)]
    del g.node[:]
    g.node.extend(keep)
    keep_i = [t for t in g.initializer if not gate(t.name)]
    del g.initializer[:]
    g.initializer.extend(keep_i)
    keep_o = [o for o in g.output if not gate(o.name)]
    del g.output[:]
    g.output.extend(keep_o)
    return m


def load_l(path):
    with Image.open(path) as im:
        return im.convert("L")


def to_input(img_l, meta):
    """Training preprocessing (PIL bilinear resize, ImageNet normalisation)."""
    s = meta["img_size"]
    x = np.asarray(img_l.convert("RGB").resize((s, s), Image.BILINEAR), dtype=np.float32) / 255.0
    x = (x - np.array(meta["mean"], np.float32)) / np.array(meta["std"], np.float32)
    return x.transpose(2, 0, 1)[None]


def synthetic(rng, n):
    """Non-X-ray images: flat, gradients, noise (white and smooth), stripes, random text."""
    out = []
    for i in range(n):
        w, h = int(rng.integers(200, 900)), int(rng.integers(200, 900))
        kind = i % 6
        if kind == 0:
            a = np.full((h, w), rng.integers(0, 256), np.uint8)
        elif kind == 1:
            t = np.linspace(0, 1, w)[None] * rng.uniform(-1, 1) + np.linspace(0, 1, h)[:, None] * rng.uniform(-1, 1)
            a = (255 * (t - t.min()) / (np.ptp(t) + 1e-6)).astype(np.uint8)
        elif kind == 2:
            a = rng.integers(0, 256, (h, w)).astype(np.uint8)
        elif kind == 3:
            small = rng.integers(0, 256, (max(2, h // 40), max(2, w // 40))).astype(np.uint8)
            a = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC))
        elif kind == 4:
            period = int(rng.integers(4, 60))
            a = ((np.arange(w)[None] // period + np.arange(h)[:, None] // period * rng.integers(0, 2)) % 2 * 255).astype(np.uint8)
        else:
            im = Image.new("L", (w, h), int(rng.integers(180, 256)))
            d = ImageDraw.Draw(im)
            for _ in range(int(rng.integers(5, 30))):
                d.text((int(rng.integers(0, w)), int(rng.integers(0, h))), "".join(chr(int(c)) for c in rng.integers(65, 90, 12)), fill=int(rng.integers(0, 80)))
            a = np.asarray(im)
        out.append(Image.fromarray(a, "L"))
    return out


def transforms_of(img):
    """Frontal film variants the classifier was not built for."""
    return [img.rotate(180), img.rotate(90, expand=True), ImageOps.invert(img)]


class Features:
    def __init__(self, meta):
        m = base_model()
        m.graph.output.append(helper.make_tensor_value_info(FEAT, TensorProto.FLOAT, None))
        self.sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        self.meta = meta

    def __call__(self, imgs):
        return np.stack([self.sess.run([FEAT], {"image": to_input(im, self.meta)})[0].reshape(-1) for im in imgs])


def fit_gate(Xpos, Xneg):
    from sklearn.linear_model import LogisticRegression
    mu, sd = Xpos.mean(0), np.concatenate([Xpos, Xneg]).std(0) + 1e-6
    X = (np.concatenate([Xpos, Xneg]) - mu) / sd
    y = np.r_[np.ones(len(Xpos)), np.zeros(len(Xneg))]
    clf = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(X, y)
    w = clf.coef_[0] / sd                       # fold standardisation into the weights
    b = clf.intercept_[0] - (clf.coef_[0] * mu / sd).sum()
    return w.astype(np.float32), np.float32(b)


def fit_ood(Xpos):
    mu = Xpos.mean(0)
    U, S, Vt = np.linalg.svd(Xpos - mu, full_matrices=False)
    var = S[:K_PCA] ** 2 / (len(Xpos) - 1)
    P = (Vt[:K_PCA].T / np.sqrt(var)).astype(np.float32)   # [960, K]: whitened projection
    return mu.astype(np.float32), P


def gate_scores(X, w, b, mu, P):
    return X @ w + b, (((X - mu) @ P) ** 2).sum(1)


def add_to_graph(w, b, mu, P, out_path):
    m = base_model()
    g = m.graph
    g.initializer.extend([numpy_helper.from_array(w.reshape(-1, 1), "gate_w"), numpy_helper.from_array(np.array([b], np.float32), "gate_b"),
                          numpy_helper.from_array(mu.reshape(1, -1), "ood_mu"), numpy_helper.from_array(P, "ood_P"),
                          numpy_helper.from_array(np.array([1], np.int64), "ood_axes"), numpy_helper.from_array(np.array([-1], np.int64), "gate_flat1")])
    g.node.extend([
        helper.make_node("Flatten", [FEAT], ["gate_feat"], axis=1),
        helper.make_node("MatMul", ["gate_feat", "gate_w"], ["gate_lin"]),
        helper.make_node("Add", ["gate_lin", "gate_b"], ["gate_lin_b"]),
        helper.make_node("Reshape", ["gate_lin_b", "gate_flat1"], ["gate_logit"]),
        helper.make_node("Sub", ["gate_feat", "ood_mu"], ["ood_c"]),
        helper.make_node("MatMul", ["ood_c", "ood_P"], ["ood_z"]),
        helper.make_node("Mul", ["ood_z", "ood_z"], ["ood_z2"]),
        helper.make_node("ReduceSum", ["ood_z2", "ood_axes"], ["ood"], keepdims=0),
    ])
    g.output.extend([helper.make_tensor_value_info("gate_logit", TensorProto.FLOAT, [1]),
                     helper.make_tensor_value_info("ood", TensorProto.FLOAT, [1])])
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-dev", type=int, default=1500)
    ap.add_argument("--ood-dir", default=str(REPO / "app" / "_local" / "ood"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--main", default=None, help="training checkout (default: $CHEXLITE_MAIN or ../chexlite)")
    a = ap.parse_args()
    global MAIN
    MAIN = main_root(a.main)
    rng = np.random.default_rng(a.seed)
    meta = json.loads((APP / "meta.json").read_text())
    feats = Features(meta)
    root = MAIN / "data" / "chexpert"

    def sample(split, view, n, seed):
        d = pd.read_csv(MAIN / "eval" / "splits" / f"{split}.csv")
        return d[d["Frontal/Lateral"] == view]["Path"].sample(n=n, random_state=seed).tolist()

    print("features: training split", flush=True)
    tr_front = [load_l(root / p) for p in sample("train", "Frontal", a.n_train, a.seed)]
    tr_lat = [load_l(root / p) for p in sample("train", "Lateral", a.n_train // 2, a.seed)]
    tr_tf = [t for im in tr_front[: a.n_train // 3] for t in transforms_of(im)]
    Xp = feats(tr_front)
    Xn = np.concatenate([feats(tr_lat), feats(tr_tf), feats(synthetic(rng, 900))])
    w, b = fit_gate(Xp, Xn)
    mu, P = fit_ood(Xp)

    print("features: dev split", flush=True)
    dv_front_imgs = [load_l(root / p) for p in sample("dev", "Frontal", a.n_dev, a.seed + 1)]
    dv = {"frontal": feats(dv_front_imgs),
          "lateral": feats([load_l(root / p) for p in sample("dev", "Lateral", min(a.n_dev, 1000), a.seed + 1)]),
          "rotated_180": feats([im.rotate(180) for im in dv_front_imgs[:300]]),
          "rotated_90": feats([im.rotate(90, expand=True) for im in dv_front_imgs[:300]]),
          "inverted": feats([ImageOps.invert(im) for im in dv_front_imgs[:300]]),
          "mirrored": feats([ImageOps.mirror(im) for im in dv_front_imgs[:300]]),
          "synthetic": feats(synthetic(np.random.default_rng(a.seed + 99), 300))}
    lg, od = gate_scores(dv["frontal"], w, b, mu, P)
    # Thresholds. A first version accepted 99% / 99.5% of DEV frontal films on each head; it rejected 2 of 4
    # openly licensed frontal films from other hospitals (app/samples), and the target clinic's films are
    # "other hospital" too. So the frontal head uses its decision boundary (logit 0, balanced classes)
    # and the distance head the 99.9th percentile of dev frontal films; both versions are reported.
    sweep = {"strict_99_99.5": (float(np.quantile(lg, 0.01)), float(np.quantile(od, 0.995))),
             "shipped_boundary_99.9": (0.0, float(np.quantile(od, 0.999)))}
    t_gate, t_ood = sweep["shipped_boundary_99.9"]
    np.savez(REPO / "app" / "_local" / "gate_features.npz", w=w, b=b, mu=mu, P=P, **{f"dev_{k}": v for k, v in dv.items()})
    res = {"thresholds": {"gate_logit_min": round(t_gate, 4), "ood_max": round(t_ood, 2)}, "rejected_share": {},
           "threshold_sweep": {}}
    for name, (tg, to) in sweep.items():
        row = {"gate_logit_min": round(tg, 4), "ood_max": round(to, 2)}
        for k, X in dv.items():
            l, o = gate_scores(X, w, b, mu, P)
            row[k] = round(float(((l < tg) | (o > to)).mean()), 4)
        res["threshold_sweep"][name] = row
    for k, X in dv.items():
        l, o = gate_scores(X, w, b, mu, P)
        res["rejected_share"][k] = {"n": len(X), "rejected": round(float(((l < t_gate) | (o > t_ood)).mean()), 4),
                                    "by_gate": round(float((l < t_gate).mean()), 4), "by_ood": round(float((o > t_ood).mean()), 4)}
    extra = Path(a.ood_dir)
    if extra.exists():
        files = sorted(p for p in extra.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if files:
            l, o = gate_scores(feats([load_l(p) for p in files]), w, b, mu, P)
            res["extra_images"] = {p.name: {"gate_logit": round(float(x), 2), "ood": round(float(y), 1),
                                            "rejected": bool(x < t_gate or y > t_ood)} for p, x, y in zip(files, l, o)}
    samples = REPO / "app" / "samples"
    if samples.exists():
        files = sorted(samples.glob("*.jpg"))
        l, o = gate_scores(feats([load_l(p) for p in files]), w, b, mu, P)
        res["sample_films"] = {p.name: {"gate_logit": round(float(x), 2), "ood": round(float(y), 1),
                                        "rejected": bool(x < t_gate or y > t_ood)} for p, x, y in zip(files, l, o)}

    # Bake into the shipped model and confirm the classifier outputs did not change.
    tmp = APP / "chexlite_gate.onnx"
    add_to_graph(w, b, mu, P, tmp)
    s0 = ort.InferenceSession(base_model().SerializeToString(), providers=["CPUExecutionProvider"])
    s1 = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
    diffs = []
    for im in dv_front_imgs[:50]:
        x = to_input(im, meta)
        p0, c0 = s0.run(["probs", "cams"], {"image": x})
        p1, c1, gl, oo = s1.run(["probs", "cams", "gate_logit", "ood"], {"image": x})
        diffs.append(max(np.abs(p0 - p1).max(), np.abs(c0 - c1).max()))
    res["classifier_outputs_max_abs_change"] = float(max(diffs))
    assert res["classifier_outputs_max_abs_change"] == 0.0
    tmp.replace(APP / "chexlite.onnx")
    meta["input_gate"] = {"gate_logit_min": t_gate, "ood_max": t_ood, "feature": FEAT, "pca_k": K_PCA,
                          "note": "accept only if gate_logit >= gate_logit_min and ood <= ood_max (logistic boundary; 99.9th pct of dev frontal distances)"}
    meta["onnx_bytes"] = (APP / "chexlite.onnx").stat().st_size
    (APP / "meta.json").write_text(json.dumps(meta, indent=2))
    (REPO / "experiments_results" / "input_gate.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
