"""SYNTHETIC CheXphoto-style robustness test: do clinician-style photos of films still get the right answer?

Real photographs of films (CheXphoto) are not available. This script simulates the common ways a phone
photo of a film differs from the digital file, applies each transform to DEV films (licensed CheXpert data,
never written to the repo), and runs the shipped app model + input gate exactly as the app does.

Pipeline per image
  original (CheXpert dev JPEG, grayscale)
    -> transform (photo simulation; photo transforms first put the film on a 1024-px camera frame)
    -> app preprocessing: convert("L") (ITU-R 601 luma, as app/preprocess.js rgbaToL), PIL BILINEAR resize
       to 224x224, replicate to 3 channels, /255, ImageNet normalisation (as app/preprocess.js imageToInput)
    -> app/model/chexlite.onnx (CPU) -> probs, and the input gate heads gate_logit / ood
    -> gate accepts iff gate_logit >= meta.input_gate.gate_logit_min and ood <= ood_max (app/app.js gateFailure)

Labels follow eval/evaluate.py study_table: blank -> 0, -1 -> uncertain (excluded for that label), study
label = first non-missing value over the study's rows; any-finding = any of the 5 labels == 1; kept if
positive or all 0. One random frontal image per kept study (seed 0), stratified to the dev positive rate.

    C:/Users/andre/chexlite/.venv/Scripts/python export/photo_robustness.py [--n 400] [--seed 0] [--main PATH]

Writes experiments_results/photo_robustness.json and docs/figures/photo_examples.png (from the openly
licensed app/samples/normal-pa.jpg) and prints a markdown summary table.
"""
import argparse
import io
import json
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import TensorProto, helper, numpy_helper
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from chexlite_paths import main_root  # noqa: E402

APP = REPO / "app" / "model"
META = json.loads((APP / "meta.json").read_text())
LABELS = META["labels"]
MEAN = np.array(META["mean"], np.float32)
STD = np.array(META["std"], np.float32)
S = META["img_size"]
FEAT = META["input_gate"]["feature"]
STUDY_RE = r"^(.*?patient\d+/study\d+)/"
WORK = 1024          # long side of the simulated camera frame for photo transforms
DOWNSCALE = 800      # messaging-app / phone export size (blur_jpeg)
JPEG_Q = 40

TRANSFORMS = ["clean", "perspective", "lightbox_glare", "screen_moire", "blur_jpeg", "combined"]
DESCRIPTION = {
    "clean": "original digital film image (reference)",
    "perspective": "film shot at an angle: random 4-corner perspective warp, corner jitter j~U(5%,12%) of film size "
                   "(each corner coordinate offset U(-j,j)), film inset 10% in a dark/gray border (background U(25,90))",
    "lightbox_glare": "photo of a film on a lightbox: perspective warp as above with a bright background (U(150,225)), "
                      "additive radial glare (one spot, centre in the middle 60%, radius 15-35% of long side, "
                      "amplitude U(60,120) gray levels, Gaussian falloff), gamma U(0.85,1.2)",
    "screen_moire": "photo of a monitor: resampled through a 0.5x sensor grid, multiplicative sinusoidal moire "
                    "(period U(5,12) px at camera resolution, random angle, depth U(4%,8%)), per-channel gains U(0.94,1.04) "
                    "(slight RGB tint), gamma U(0.8,1.25), Gaussian blur sigma U(0.6,1.0)",
    "blur_jpeg": "phone + messaging app: motion blur (length 7-15 px, random angle) or defocus blur (sigma U(1,2)) "
                 "with prob 0.5 each, downscale to 800 px long side (Lanczos), JPEG quality 40",
    "combined": "perspective (dark/gray border) + glare (as lightbox_glare, dark background) + blur_jpeg",
}


def f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


# ---------- sampling (eval/evaluate.py study rule) ----------
def sample_studies(main, n, seed):
    d = pd.read_csv(main / "eval" / "splits" / "dev.csv")
    st = d["Path"].str.extract(STUDY_RE)[0]
    if st.isna().any():
        raise SystemExit("could not parse study ids from dev.csv paths")
    y = d[LABELS].fillna(0.0).replace(-1.0, np.nan)
    y["study"] = st
    ys = y.groupby("study")[LABELS].first()
    pos_all = (ys == 1).any(axis=1)
    neg_all = (ys == 0).all(axis=1)
    kept = set(ys.index[pos_all | neg_all])
    fr = d[d["Frontal/Lateral"] == "Frontal"].assign(study=st).sample(frac=1, random_state=seed)
    fr = fr.drop_duplicates("study").set_index("study")["Path"]
    pop = sorted(s for s in fr.index if s in kept)
    pos_pop = [s for s in pop if pos_all[s]]
    neg_pop = [s for s in pop if not pos_all[s]]
    rate = len(pos_pop) / len(pop)
    n_pos = int(round(n * rate))
    rng = np.random.default_rng(seed)
    sel_pos = list(rng.choice(pos_pop, n_pos, replace=False))
    sel_neg = list(rng.choice(neg_pop, n - n_pos, replace=False))
    sel = sel_pos + sel_neg
    paths = fr.loc[sel].tolist()
    pos = np.array([True] * n_pos + [False] * (n - n_pos))
    info = {"studies_eligible_with_frontal": len(pop), "population_positive_rate": rate,
            "n_studies": n, "n_positive": n_pos, "n_negative": n - n_pos, "positive_rate_sample": n_pos / n}
    return paths, pos, info


# ---------- photo transforms (inputs/outputs: float32 gray (H,W), float32 RGB (H,W,3), or PIL) ----------
def to_work(g_u8):
    im = Image.fromarray(g_u8)
    sc = WORK / max(im.size)
    if abs(sc - 1) > 1e-6:
        im = im.resize((round(im.width * sc), round(im.height * sc)), Image.BICUBIC)
    return np.asarray(im, np.float32)


def perspective(g, rng, bg_lo, bg_hi):
    H, W = g.shape
    j = rng.uniform(0.05, 0.12)
    m = 0.10
    base = np.float32([[W * m, H * m], [W * (1 - m), H * m], [W * (1 - m), H * (1 - m)], [W * m, H * (1 - m)]])
    jit = rng.uniform(-j, j, (4, 2)) * np.array([0.8 * W, 0.8 * H])
    dst = (base + jit).astype(np.float32)
    src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(src, dst)
    bg = float(rng.uniform(bg_lo, bg_hi))
    return cv2.warpPerspective(g, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)


def glare_gamma(g, rng):
    H, W = g.shape
    cy, cx = rng.uniform(0.2, 0.8) * H, rng.uniform(0.2, 0.8) * W
    R = rng.uniform(0.15, 0.35) * max(H, W)
    A = rng.uniform(60, 120)
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    r2 = ((yy - np.float32(cy)) ** 2 + (xx - np.float32(cx)) ** 2) / np.float32(R * R)
    g = g + np.float32(A) * np.exp(-r2)
    gamma = rng.uniform(0.85, 1.2)
    return (255 * (np.clip(g, 0, 255) / 255) ** gamma).astype(np.float32)


def screen_moire(g, rng):
    H, W = g.shape
    small = cv2.resize(g, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    g = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    p = rng.uniform(5, 12)
    ang = rng.uniform(0, np.pi)
    a = rng.uniform(0.04, 0.08)
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    u = xx * np.float32(np.cos(ang)) + yy * np.float32(np.sin(ang))
    g = (g * (1 - np.float32(a) * (0.5 + 0.5 * np.sin(np.float32(2 * np.pi / p) * u)))).astype(np.float32)
    gains = rng.uniform(0.94, 1.04, 3)
    rgb = np.stack([g * gains[c] for c in range(3)], -1).astype(np.float32)
    gamma = rng.uniform(0.8, 1.25)
    rgb = 255 * (np.clip(rgb, 0, 255) / 255) ** gamma
    return cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), rng.uniform(0.6, 1.0))


def blur_jpeg(g, rng):
    if rng.random() < 0.5:
        k = int(rng.integers(7, 16))
        ang = float(rng.uniform(0, 180))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), ang, 1.0), (k, k))
        ker /= ker.sum()
        g = cv2.filter2D(g, -1, ker)
        blur = {"type": "motion", "length_px": k, "angle_deg": ang}
    else:
        sig = float(rng.uniform(1.0, 2.0))
        g = cv2.GaussianBlur(g, (0, 0), sig)
        blur = {"type": "defocus", "sigma_px": sig}
    im = as_pil(g)
    if max(im.size) > DOWNSCALE:
        sc = DOWNSCALE / max(im.size)
        im = im.resize((round(im.width * sc), round(im.height * sc)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=JPEG_Q)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    out.blur_params = blur  # not used downstream; kept for debugging only
    return out


def as_pil(x):
    if isinstance(x, Image.Image):
        return x
    u8 = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    return Image.fromarray(u8, "L" if u8.ndim == 2 else "RGB")


def apply(name, g_orig, rng):
    """g_orig: uint8 gray array of the original film image."""
    if name == "clean":
        return Image.fromarray(g_orig, "L")
    g = to_work(g_orig)
    if name == "perspective":
        return as_pil(perspective(g, rng, 25, 90))
    if name == "lightbox_glare":
        return as_pil(glare_gamma(perspective(g, rng, 150, 225), rng))
    if name == "screen_moire":
        return as_pil(screen_moire(g, rng))
    if name == "blur_jpeg":
        return blur_jpeg(g, rng)
    if name == "combined":
        return blur_jpeg(glare_gamma(perspective(g, rng, 25, 90), rng), rng)
    raise ValueError(name)


# ---------- app preprocessing (app/preprocess.js: L, bilinear resize, replicate, normalise) ----------
def app_input(pil):
    L = pil.convert("L").resize((S, S), Image.BILINEAR)
    x = np.asarray(L, np.float32) / np.float32(255.0)
    x = np.stack([(x - MEAN[c]) / STD[c] for c in range(3)])
    return x[None].astype(np.float32)


# ---------- model + gate ----------
def load_session(threads=4):
    m = onnx.load(str(APP / "chexlite.onnx"))
    m.graph.output.append(helper.make_tensor_value_info(FEAT, TensorProto.FLOAT, None))
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer if t.name.startswith(("gate_", "ood_"))}
    return sess, inits


def run_one(sess, x):
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, sess.run(None, {"image": x})))
    return out["probs"].reshape(-1)[:5], float(out["gate_logit"].reshape(-1)[0]), float(out["ood"].reshape(-1)[0]), \
        out[FEAT].reshape(-1)


def gate_accept(gl, od):
    g = META["input_gate"]
    return (gl >= g["gate_logit_min"]) & (od <= g["ood_max"])


def referral_metrics(score, pos, refer, acc=None):
    if acc is None:
        acc = np.ones_like(pos, bool)
    m = acc
    tp = (refer & pos & m).sum()
    fn = (~refer & pos & m).sum()
    tn = (~refer & ~pos & m).sum()
    fp = (refer & ~pos & m).sum()
    out = {"n": int(m.sum()), "sensitivity": f(tp / max(tp + fn, 1)), "specificity": f(tn / max(tn + fp, 1))}
    try:
        out["auroc"] = f(roc_auc_score(pos[m], score[m]))
    except ValueError:
        out["auroc"] = None
    return out


# ---------- per-image worker (parallel over studies; each process has its own session) ----------
_TL = threading.local()


def _thread_state():
    if not hasattr(_TL, "sess"):
        sess, inits = load_session(threads=1)
        _TL.sess = sess
        _TL.gate = (inits["gate_w"].reshape(-1), float(inits["gate_b"].reshape(-1)[0]),
                    inits["ood_mu"].reshape(-1), inits["ood_P"])
    return _TL.sess, _TL.gate


def _work_image(job):
    i, path, seed = job
    sess, (w, b, mu, P) = _thread_state()
    with Image.open(path) as im:
        g0 = np.asarray(im.convert("L"), np.uint8)
    res = {"P": {}, "GL": {}, "OD": {}, "gate_err": (0.0, 0.0, 0.0)}
    for ti, t in enumerate(TRANSFORMS):
        pil = apply(t, g0, np.random.default_rng([seed, ti, i]))
        probs, gl, od, feat = run_one(sess, app_input(pil))
        res["P"][t], res["GL"][t], res["OD"][t] = probs, gl, od
        if t == "clean":
            glp = float(feat @ w + b)
            odp = float(((feat - mu) @ P) ** 2 @ np.ones(P.shape[1]))
            res["gate_err"] = (abs(glp - gl), abs(odp - od), abs(odp - od) / max(abs(od), 1e-6))
    return i, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--main", default=None, help="training checkout with data/chexpert (default: see chexlite_paths.py)")
    a = ap.parse_args()
    t0 = time.perf_counter()
    main_dir = main_root(a.main)
    root = Path(os.environ.get("CHEXPERT_ROOT", main_dir / "data" / "chexpert"))  # same override as onnx_eval.py
    if not root.is_absolute():
        root = main_dir / root
    sess, inits = load_session()
    thr = np.array([META["flag_thresholds"][l] for l in LABELS])
    rthr = META["refer_threshold"]

    # numpy re-implementation of the gate from the feature vector, to check the ONNX gate heads
    w = inits["gate_w"].reshape(-1)
    b = float(inits["gate_b"].reshape(-1)[0])
    mu = inits["ood_mu"].reshape(-1)
    P = inits["ood_P"]

    def gate_np(feat):
        return float(feat @ w + b), float(((feat - mu) @ P) ** 2 @ np.ones(P.shape[1]))

    paths, pos, sinfo = sample_studies(main_dir, a.n, a.seed)
    print(f"sampled {len(paths)} studies: {sinfo['n_positive']} positive, {sinfo['n_negative']} negative", flush=True)

    def load_gray(p):
        with Image.open(root / p) as im:
            return np.asarray(im.convert("L"), np.uint8)

    # ---- run all transforms ----
    P_all = {t: np.zeros((len(paths), 5)) for t in TRANSFORMS}
    GL = {t: np.zeros(len(paths)) for t in TRANSFORMS}
    OD = {t: np.zeros(len(paths)) for t in TRANSFORMS}
    gate_err = {"logit": 0.0, "ood": 0.0, "ood_rel": 0.0}
    jobs = [(i, str(root / p), a.seed) for i, p in enumerate(paths)]
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for k, (i, res) in enumerate(ex.map(_work_image, jobs)):
            for t in TRANSFORMS:
                P_all[t][i], GL[t][i], OD[t][i] = res["P"][t], res["GL"][t], res["OD"][t]
            gate_err["logit"] = max(gate_err["logit"], res["gate_err"][0])
            gate_err["ood"] = max(gate_err["ood"], res["gate_err"][1])
            gate_err["ood_rel"] = max(gate_err["ood_rel"], res["gate_err"][2])
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(paths)} images", flush=True)

    # ---- gate reproduction and sanity on a larger dev frontal set (same sampling as export/input_gate.py) ----
    d = pd.read_csv(main_dir / "eval" / "splits" / "dev.csv")
    sanity_paths = d[d["Frontal/Lateral"] == "Frontal"]["Path"].sample(n=1500, random_state=1).tolist()
    acc_s, gl_s, od_s = [], [], []
    for p in sanity_paths:
        _, gl, od, _ = run_one(sess, app_input(Image.fromarray(load_gray(p), "L")))
        gl_s.append(gl)
        od_s.append(od)
    gl_s, od_s = np.array(gl_s), np.array(od_s)
    acc_s = gate_accept(gl_s, od_s)
    sanity = {"n": len(sanity_paths), "accepted_share": f(acc_s.mean()), "rejected_share": f(1 - acc_s.mean()),
              "readme_claim_rejected_share": 0.0027,
              "note": "these dev films were used to set the gate thresholds, so this is a reproduction check, not a held-out test"}

    # ---- metrics ----
    clean_P = P_all["clean"]
    clean_score = clean_P.max(1)
    clean_refer = clean_score >= rthr
    clean_flag = clean_P >= thr
    results = {}
    for t in TRANSFORMS:
        Pt = P_all[t]
        acc = gate_accept(GL[t], OD[t])
        score = Pt.max(1)
        refer = score >= rthr
        flags = Pt >= thr
        flip = refer != clean_refer
        results[t] = {
            "gate_acceptance": f(acc.mean()),
            "referral_auroc_accepted_only": referral_metrics(score, pos, refer, acc)["auroc"],
            "referral_auroc_all_images_classifier_only": referral_metrics(score, pos, refer)["auroc"],
            "referral_accepted_only": {k: v for k, v in referral_metrics(score, pos, refer, acc).items() if k != "auroc"},
            "referral_all_images_classifier_only": {k: v for k, v in referral_metrics(score, pos, refer).items() if k != "auroc"},
            "referral_flip_rate_all": f(flip.mean()),
            "positive_to_not_referred_share_of_positives": f((clean_refer & ~refer & pos).sum() / pos.sum()),
            "positive_to_not_referred_and_gate_accepted_share_of_positives": f((clean_refer & ~refer & pos & acc).sum() / pos.sum()),
            "negative_to_referred_share_of_negatives": f((~clean_refer & refer & ~pos).sum() / (~pos).sum()),
            "mean_abs_prob_change": {l: f(np.abs(Pt[:, k] - clean_P[:, k]).mean()) for k, l in enumerate(LABELS)},
            "flag_flip_rate": {l: f((flags[:, k] != clean_flag[:, k]).mean()) for k, l in enumerate(LABELS)},
            "flag_on_to_off_share_of_clean_flagged": {l: f((clean_flag[:, k] & ~flags[:, k]).sum() / max(clean_flag[:, k].sum(), 1))
                                                     for k, l in enumerate(LABELS)},
            "flag_off_to_on_share_of_clean_unflagged": {l: f((~clean_flag[:, k] & flags[:, k]).sum() / max((~clean_flag[:, k]).sum(), 1))
                                                       for k, l in enumerate(LABELS)},
            "gate_logit_median": f(np.median(GL[t])),
            "ood_median": f(np.median(OD[t])),
        }

    runtime = time.perf_counter() - t0
    out = {
        "synthetic": True,
        "summary": "SYNTHETIC CheXphoto-style robustness test on dev films. Transforms simulate photos of films; "
                   "they are not real photographs. The classifier and gate were never trained on dev films, but the "
                   "gate thresholds were set on dev frontal films.",
        "dataset": {"split": "dev", "seed": a.seed, "one_frontal_image_per_study": True,
                    "label_rule": "eval/evaluate.py study_table; any-finding; uncertain-only studies excluded", **sinfo},
        "app": {"model": "app/model/chexlite.onnx", "img_size": S, "labels": LABELS,
                "refer_threshold": rthr, "flag_thresholds": META["flag_thresholds"], "input_gate": META["input_gate"],
                "work_frame_long_side_px_for_photo_transforms": WORK, "blur_jpeg_downscale_px": DOWNSCALE,
                "jpeg_quality": JPEG_Q},
        "transforms": {t: DESCRIPTION[t] for t in TRANSFORMS},
        "gate_reproduction": {"n_clean_images": len(paths),
                              "max_abs_diff_gate_logit_vs_numpy": gate_err["logit"],
                              "max_abs_diff_ood_vs_numpy": gate_err["ood"],
                              "max_rel_diff_ood_vs_numpy": gate_err["ood_rel"]},
        "gate_sanity_dev_frontal": sanity,
        "results": results,
        "runtime_seconds": round(runtime, 1),
    }
    res_path = REPO / "experiments_results" / "photo_robustness.json"
    res_path.write_text(json.dumps(out, indent=2))

    # ---- figure from the openly licensed sample (never a dev image) ----
    make_figure(sess_fn=None, seed=a.seed)

    # ---- markdown summary ----
    lines = ["| Transform | Gate accepts | AUROC (accepted) | Sens / Spec (accepted) | Referral flips | Positive -> not referred | Negative -> referred | Mean abs prob change | Mean flag flip rate |",
             "|---|---|---|---|---|---|---|---|---|"]
    for t in TRANSFORMS:
        r = results[t]
        ra = r["referral_accepted_only"]
        lines.append(
            f"| {t} | {100 * r['gate_acceptance']:.1f}% | {r['referral_auroc_accepted_only']:.3f} | "
            f"{100 * ra['sensitivity']:.1f}% / {100 * ra['specificity']:.1f}% | {100 * r['referral_flip_rate_all']:.1f}% | "
            f"{100 * r['positive_to_not_referred_share_of_positives']:.1f}% | {100 * r['negative_to_referred_share_of_negatives']:.1f}% | "
            f"{np.mean(list(r['mean_abs_prob_change'].values())):.3f} | {np.mean(list(r['flag_flip_rate'].values())):.3f} |")
    print("\n".join(lines))
    print(f"\nclean gate acceptance on {sanity['n']} dev frontal films: {100 * sanity['accepted_share']:.2f}% "
          f"(README: 99.73%)")
    print(f"gate reproduction (numpy vs ONNX, {len(paths)} clean films): max |d logit| {gate_err['logit']:.2e}, "
          f"max |d ood| {gate_err['ood']:.2e}")
    print(f"runtime {runtime:.1f} s")
    print(f"wrote {res_path}")


def make_figure(sess_fn, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    src = REPO / "app" / "samples" / "normal-pa.jpg"
    with Image.open(src) as im:
        g0 = np.asarray(im.convert("L"), np.uint8)
    fig, axes = plt.subplots(2, 3, figsize=(10, 8.4))
    for ti, (t, ax) in enumerate(zip(TRANSFORMS, axes.ravel())):
        rng = np.random.default_rng([seed, ti, 10 ** 6])
        pil = apply(t, g0, rng).convert("L")
        ax.imshow(np.asarray(pil), cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    fig.suptitle("Synthetic photo transforms (openly licensed sample film, CC0 / CC BY-SA; not a CheXpert image)", fontsize=10)
    fig.tight_layout()
    out = REPO / "docs" / "figures" / "photo_examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
