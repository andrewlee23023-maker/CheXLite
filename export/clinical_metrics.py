"""Clinical operating-point metrics for the shipped referral threshold, from experiments_results/final_valid.json.

Reads the one-time CheXpert VALID result (no new model run, no labels needed) and writes
experiments_results/clinical_metrics.json plus a markdown summary to stdout:
  * sensitivity, specificity, PPV, NPV at the shipped referral threshold, with Wilson 95% CIs
  * prevalence sweep (per 1,000 patients) using the observed sensitivity and specificity
  * baselines on valid: refer everyone, refer no one, ChexLite
  * per-label AUROC against the published CheXpert approaches (Irvin et al. 2019, Table 3)

    python export/clinical_metrics.py
"""
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "experiments_results" / "final_valid.json"
OUT = REPO / "experiments_results" / "clinical_metrics.json"

PREVALENCES = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.64]
LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

PUBLISHED_SOURCE = ("Irvin et al. 2019, CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels "
                    "and Expert Comparison, AAAI; arXiv:1901.07031 v1, Table 3, validation set "
                    "(same 200-study validation set; ensembles of 30 DenseNet-121 checkpoints).")
PUBLISHED = {
    "U-Ignore": [0.818, 0.828, 0.938, 0.934, 0.928],
    "U-Zeros": [0.811, 0.840, 0.932, 0.929, 0.931],
    "U-Ones": [0.858, 0.832, 0.899, 0.941, 0.934],
    "U-SelfTrained": [0.833, 0.831, 0.939, 0.935, 0.932],
    "U-MultiClass": [0.821, 0.854, 0.937, 0.928, 0.936],
}


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def ratio(a, b):
    return a / b if b else None


def r4(x):
    return None if x is None else round(x, 4)


def r1(x):
    return None if x is None else round(x, 1)


def clinical_at_threshold(op):
    tp, fn, tn, fp = op["tp"], op["fn"], op["tn"], op["fp"]
    n = tp + fn + tn + fp
    sens, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
    ppv, npv = ratio(tp, tp + fp), ratio(tn, tn + fn)
    return {
        "threshold": op["threshold"],
        "n_studies": n,
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "sensitivity": {"value": r4(sens), "ci95": wilson(tp, tp + fn)},
        "specificity": {"value": r4(spec), "ci95": wilson(tn, tn + fp)},
        "ppv": {"value": r4(ppv), "ci95": wilson(tp, tp + fp)},
        "npv": {"value": r4(npv), "ci95": wilson(tn, tn + fn)},
        "no_referral": {
            "count": tn + fn,
            "with_finding_missed": fn,
            "share_of_no_referral_with_finding": r4(ratio(fn, tn + fn)),
        },
        "referral_rate": r4((tp + fp) / n),
    }


def sweep(sens, spec):
    rows = []
    for p in PREVALENCES:
        P = 1000 * p
        N = 1000 - P
        tp, fn = sens * P, (1 - sens) * P
        tn, fp = spec * N, (1 - spec) * N
        referred = tp + fp
        avoided = 1000 - referred
        rows.append({
            "prevalence": p,
            "referred_per_1000": r1(referred),
            "missed_per_1000": r1(fn),
            "npv": r4(ratio(tn, tn + fn)),
            "ppv": r4(ratio(tp, tp + fp)),
            "referral_reduction": r4(avoided / 1000),
            "referrals_avoided_per_1000": r1(avoided),
            "positives_missed_per_100_avoided": r1(ratio(100 * fn, avoided)),
        })
    return rows


def baselines(prev, sens, spec, ref_rate):
    def row(name, s, rr):
        missed = prev * 1000 * (1 - s)
        avoided = 1000 * (1 - rr)
        return {
            "strategy": name,
            "sensitivity": r4(s),
            "referral_rate": r4(rr),
            "referral_reduction": r4(1 - rr),
            "missed_per_1000": r1(missed),
            "missed_per_200": r1(missed * 200 / 1000),
            "positives_missed_per_100_avoided": r1(ratio(100 * missed, avoided)),
        }
    return [
        row("refer everyone", 1.0, 1.0),
        row("refer no one", 0.0, 0.0),
        row("ChexLite (shipped threshold)", sens, ref_rate),
    ]


def published_comparison(per_label):
    chex = [per_label[l] for l in LABELS]
    rows = []
    for name, vals in PUBLISHED.items():
        rows.append({
            "approach": name,
            "auroc": dict(zip(LABELS, vals)),
            "mean_auroc": r4(sum(vals) / len(vals)),
            "chexlite_minus_approach": {l: r4(c - v) for l, c, v in zip(LABELS, chex, vals)},
            "chexlite_minus_approach_mean": r4(sum(chex) / 5 - sum(vals) / 5),
        })
    best = {}
    for i, l in enumerate(LABELS):
        name = max(PUBLISHED, key=lambda k: PUBLISHED[k][i])
        best[l] = {"approach": name, "auroc": PUBLISHED[name][i],
                   "chexlite_minus_best": r4(chex[i] - PUBLISHED[name][i])}
    best_mean = sum(b["auroc"] for b in best.values()) / 5
    return {
        "source": PUBLISHED_SOURCE,
        "chexlite": {"auroc": per_label, "mean_auroc": r4(sum(chex) / 5)},
        "approaches": rows,
        "best_per_label": best,
        "best_per_label_mean_auroc": r4(best_mean),
        "chexlite_minus_best_mean": r4(sum(chex) / 5 - best_mean),
        "notes": [
            "Published rows are 30-checkpoint DenseNet-121 ensembles; ChexLite is a single MobileNetV3-Large model.",
            "Best-per-label takes the maximum over five uncertainty strategies, chosen after seeing results, so it is optimistic.",
            "N=200 validation studies: per-label AUROC confidence intervals are wide, so small gaps are not meaningful.",
        ],
    }


def markdown(out):
    c = out["clinical_at_shipped_threshold"]
    lines = []
    lines.append("## ChexLite clinical metrics (CheXpert valid, n=200)\n")
    lines.append(f"Shipped referral threshold: {c['threshold']} (chosen on dev before valid was scored)\n")
    lines.append("### Operating point at shipped threshold\n")
    lines.append("| Metric | Value | 95% Wilson CI |")
    lines.append("|---|---|---|")
    for key, label in [("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
                       ("ppv", "PPV"), ("npv", "NPV")]:
        lines.append(f"| {label} | {c[key]['value']:.3f} | [{c[key]['ci95'][0]:.3f}, {c[key]['ci95'][1]:.3f}] |")
    nr = c["no_referral"]
    lines.append(f"\nNo referral: {nr['count']} of {c['n_studies']} studies; "
                 f"{nr['with_finding_missed']} of them had a finding (missed, "
                 f"{100 * nr['share_of_no_referral_with_finding']:.1f}% of no-referrals).\n")

    lines.append("### Prevalence sweep (per 1,000 patients; observed sens/spec held fixed)\n")
    lines.append("| Prevalence | Referred | Missed | NPV | PPV | Referral reduction | Missed per 100 referrals avoided |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in out["prevalence_sweep"]:
        lines.append(f"| {r['prevalence']:.2f} | {r['referred_per_1000']:.0f} | {r['missed_per_1000']:.0f} | "
                     f"{r['npv']:.3f} | {r['ppv']:.3f} | {100 * r['referral_reduction']:.1f}% | "
                     f"{r['positives_missed_per_100_avoided']:.1f} |")
    lines.append(f"\n_{out['prevalence_sweep_note']}_\n")

    lines.append("### Baselines on valid\n")
    lines.append("| Strategy | Sensitivity | Referral rate | Missed per 1,000 | Missed per 200 | Missed per 100 referrals avoided |")
    lines.append("|---|---|---|---|---|---|")
    for b in out["baselines"]:
        ppa = "n/a" if b["positives_missed_per_100_avoided"] is None else f"{b['positives_missed_per_100_avoided']:.1f}"
        lines.append(f"| {b['strategy']} | {b['sensitivity']:.3f} | {b['referral_rate']:.3f} | "
                     f"{b['missed_per_1000']:.0f} | {b['missed_per_200']:.0f} | {ppa} |")
    lines.append("")

    p = out["published_comparison"]
    lines.append("### Per-label AUROC vs published CheXpert approaches (validation set)\n")
    header = "| Approach | " + " | ".join(LABELS) + " | Mean |"
    lines.append(header)
    lines.append("|" + "---|" * (len(LABELS) + 2))
    lines.append("| **ChexLite** | " + " | ".join(f"{p['chexlite']['auroc'][l]:.3f}" for l in LABELS)
                 + f" | **{p['chexlite']['mean_auroc']:.3f}** |")
    for a in p["approaches"]:
        lines.append(f"| {a['approach']} | " + " | ".join(f"{a['auroc'][l]:.3f}" for l in LABELS)
                     + f" | {a['mean_auroc']:.3f} |")
    lines.append("| Best per label | " + " | ".join(f"{p['best_per_label'][l]['auroc']:.3f}" for l in LABELS)
                 + f" | {p['best_per_label_mean_auroc']:.3f} |")
    lines.append("| ChexLite minus best | " + " | ".join(f"{p['best_per_label'][l]['chexlite_minus_best']:+.3f}" for l in LABELS)
                 + f" | {p['chexlite_minus_best_mean']:+.3f} |")
    lines.append(f"\nSource: {p['source']}\n")
    return "\n".join(lines) + "\n"


def main():
    r = json.loads(SRC.read_text(encoding="utf-8"))
    op = r["referral_shipped_threshold_from_dev"]
    clin = clinical_at_threshold(op)
    sens, spec = op["sensitivity"], op["specificity"]
    ref_rate = op["referral_rate"]
    prev = r["prevalence_any"]
    per_label = r["per_label_auroc"]

    out = {
        "source": "experiments_results/final_valid.json",
        "prevalence_any": prev,
        "clinical_at_shipped_threshold": clin,
        "prevalence_sweep": sweep(sens, spec),
        "prevalence_sweep_note": ("Assumes sensitivity and specificity transfer unchanged across prevalence. "
                                  "In practice they depend on the case mix (subtle vs obvious findings, "
                                  "referral population), so this is arithmetic, not a forecast."),
        "prevalence_sweep_assumption": "sensitivity and specificity transfer unchanged across prevalence (spectrum caveat)",
        "baselines": baselines(prev, sens, spec, ref_rate),
        "published_comparison": published_comparison(per_label),
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(markdown(out))


if __name__ == "__main__":
    main()
