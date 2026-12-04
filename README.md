# ChexLite

**Problem and user.** Many clinics that take chest X-rays have no radiologist on site, so films wait days for a remote read or are read by a GP or nurse. At the point of care the question is often whether a film needs a radiologist, and where to look.

**What the app does.** ChexLite is an offline second look for that clinician. A 17 MB MobileNetV3 model runs in the browser. It scores five CheXpert findings (atelectasis, cardiomegaly, consolidation, edema, pleural effusion), shows a heatmap and region per finding, and recommends referral or not. It is a triage aid, not a diagnosis. An optional on-device note model writes a short note, shown only if a deterministic verifier finds it consistent with the model output.

**Headline result.** On 200 CheXpert valid studies, mean AUROC is 0.865 [0.839–0.889]. With the referral threshold frozen on dev, referral sensitivity is 92.2% [86.2–95.7] (118 of 128 positive studies), specificity 65.3%, and referral rate 71.5%. Sensitivity is below the 95% target; we report it rather than retune on valid.

**Biggest limitations.** Valid is the only held-out set (200 studies, wide CIs). Training labels come from report text. The cardiomegaly flag catches 48% of cardiomegaly cases, and heatmaps are coarse. Training data come from one US hospital. It says nothing about TB or other findings. Photos of films degrade the model, in a synthetic test and in a small real-photo test where a tilted photo missed an enlarged heart. Phone speed was measured on one iPhone 15 only.

**Demo:** [live demo](https://andrewlee23023-maker.github.io/CheXLite/)

**Video:** _link to be added_

## What the numbers mean for a clinic

At the shipped threshold, the negative predictive value (NPV) on valid is **82.5%** (95% CI 70.6–90.2). Of 200 studies, 57 got "no referral" and 10 of those had a finding (about 1 in 6). Versus referring everyone, ChexLite cuts referrals by 28.5% (71.5% referred), at the cost of 10 missed studies per 200 (50 per 1,000).

Valid is 64% positive, an enriched academic set, so the NPV depends on prevalence. The table holds sensitivity and specificity at their valid values:

| Prevalence | Referred per 1,000 | Missed per 1,000 | NPV |
|---|---|---|---|
| 5% | 376 | 4 | 99.4% |
| 10% | 405 | 8 | 98.7% |
| 20% | 462 | 16 | 97.1% |
| 30% | 520 | 23 | 95.1% |
| 64% (valid) | 715 | 50 | 82.5% |

This assumes sensitivity and specificity transfer across prevalence, which is unlikely since they depend on case mix. It is arithmetic, not a forecast. Sweep, baselines and code: [`experiments_results/clinical_metrics.json`](experiments_results/clinical_metrics.json), [`export/clinical_metrics.py`](export/clinical_metrics.py).

## AI assistance disclosure

Claude Code (Anthropic's Claude models: an Opus orchestrator with Haiku subagents) wrote most of the code, this README and the docs. Claude also ran the experiment loop (agents in `.claude/agents/`, protocol in `CLAUDE.md`), wrote the Claude-written training notes for the note model, and performed the AI "external review" and "judge review" rounds (seven rounds; every "review" mentioned in this repo was an AI review by Claude). Review texts are not kept in the repo. The human author decided personally:

- **The problem and the user:** offline chest X-ray triage for clinics without a radiologist, framed as refer / don't-refer, not a diagnosis.
- **The evaluation rules:** a frozen eval (agents may not edit `eval/`), no valid or test scoring during the loop, and thresholds frozen on dev before valid is scored.
- **Every valid run:** each of the three runs in `experiments/valid_runs.log` (2026-11-24, 11-28, 11-29) happened only after the author approved it (approvals were given in the Claude Code chat and are not recorded in the repo), and the author capped valid at those three.
- **The reviews:** the author commissioned each AI judge review and chose which of its fixes to make.

## Problem and who has it

The user is a GP, clinical officer or nurse at a clinic that takes chest X-rays but has no radiologist on site.
Today that clinician reads the film themselves, or sends it for a remote read and waits, often days. At the
point of care the question is usually not "what is the diagnosis" but "does this film need a radiologist, and
where should I look?" WHO's tuberculosis screening guidance makes the same point: radiologists are scarce in many
settings, and chest films are often read by general practitioners without radiology training
([WHO, 2021](https://tbksp.who.int/en/node/1318)). More broadly, an estimated two-thirds of the world's population
lacks adequate access to basic medical imaging ([Mbewe et al., Pan Afr Med J 2020](https://doi.org/10.11604/pamj.2020.36.32.21043)).
ChexLite does not fix missing X-ray machines; it targets clinics that have one but no radiologist. ChexLite answers that for five findings (the CheXpert competition labels: atelectasis,
cardiomegaly, consolidation, edema, pleural effusion). It works offline, because these clinics often have poor
connectivity, and it is a second look, not a replacement for the radiologist. We have not yet spoken to
clinicians in this setting (see Limitations).

## What the clinician sees

**Try it:** [live demo](https://andrewlee23023-maker.github.io/CheXLite/) · sample films:
[normal](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/normal-pa.jpg),
[enlarged heart](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/cardiomegaly.jpg),
[edema + enlarged heart](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/heart-failure.jpg),
[pleural effusion](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/left-effusion.jpg),
[subtle pneumonia (borderline)](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/pneumonia-rul.jpg),
[lateral view (rejected)](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/lateral-view.jpg).
The samples are openly licensed films from Wikimedia Commons (one originally from the CDC), not CheXpert (`app/samples/ATTRIBUTION.md`).
On the pleural effusion sample the score is high (0.97), but the heatmap points to the central chest, not
the left base; a caption under that sample says so. The borderline sample's heatmap also misses the area its
source describes. Heatmaps are coarse pointers, not outlines.

0. **Input check:** if the image is not a frontal chest X-ray (lateral, another body part, a photo of
   something that isn't a chest film, blank), the app says so and shows no result. Photos of chest films
   are accepted; see "Photos of films" under Evaluation for how they affect results.
1. **Decision:** "Suggest referral" or "No referral suggested", decided by the any-finding score against
   the referral threshold (the score itself is not shown; the note states whether it crossed). If a finding
   is flagged but the overall score stays below the referral threshold, the title says "Take a closer look".
2. **Findings:** a score bar for each label, with the flag threshold at the bar's midpoint.
3. **Where to look:** a Grad-CAM heatmap per finding, computed inside the ONNX graph, plus a plain
   region name ("left lower zone").
4. **Note:** a templated note by default. Opt in to on-device AI notes (one-time ~235 MB download: ~172 MB of weights plus tokenizer and runtime); the
   app shows the AI note **only if** the verifier finds it consistent with the model output.

## Method

**Image model.** `mobilenetv3_large_100` (ImageNet-pretrained, timm), 224 px, 5 sigmoid outputs, trained
on CheXpert-v1.0-small. Uncertain labels follow the CheXpert paper's per-label policy (U-ones for
atelectasis, edema and effusion; U-zeros for consolidation), except cardiomegaly, where they are ignored
(a change kept by the loop below). Studies are scored by the maximum over their images. Export: ONNX,
~17 MB fp32, with an analytic Grad-CAM head checked against autograd at export (`export/export_onnx.py` asserts probabilities within 1e-5 and Grad-CAM maps within 1e-4).

**The app computes what was evaluated.** The browser reproduces the training preprocessing: `app/preprocess.js`
ports PIL's grayscale and antialiased bilinear resize, fixed-point arithmetic included, and
`tests/test_resize.mjs` checks it byte for byte against Pillow. On 300 dev films the app's probabilities match
the Python pipeline within 1e-5, with 0 flag and 0 referral changes (`tests/browser_parity.py`,
`experiments_results/browser_parity.json`). An AI review (Claude) found the earlier canvas resize changed at
least one flag on 21% of films; we reproduced that (62/300 films, 6 referral changes) before fixing it, so the
valid numbers describe what a clinician sees.

**Input gate** (`export/input_gate.py`). Two small heads on the classifier's pooled features, baked into the
ONNX file: a logistic frontal-or-not head (trained on frontal vs. lateral films, upside-down, rotated and
inverted frontal films, and synthetic non-X-ray images), and a Mahalanobis distance to frontal training films
(top 64 principal components). The classifier's outputs are unchanged.

**Experiment loop (eval hygiene).** One experiment per iteration: an analyst proposes ideas, an experimenter
edits `src/` and trains, and an auditor checks the diff for leakage or rule-breaking. `scripts/ratchet.py`
keeps a commit only if dev mean AUROC beats the best by at least 0.002, otherwise it `git reset`s. The main
value was the scaffolding: a frozen eval (tag `eval-frozen`, sha256 manifest) checked before every run, and a
fixed budget (`eval/budget.yaml`: 40k images, 2 epochs).

| Experiment (dev, 40k-image budget) | Mean AUROC [95% CI] | Kept |
|---|---|---|
| Baseline, MobileNetV3 224 px | 0.7956 [0.7901, 0.8011] | yes |
| Cardiomegaly uncertain: zeros → ignore | **0.7986** [0.7935, 0.8046] | yes |
| Pleural effusion uncertain: ones → ignore | 0.7961 | no |
| Image size 224 → 320 | 0.7990 | no (+0.0004, within noise) |
| BCE pos_weight | 0.7956 | no |
| Backbone → EfficientNet-B0 | 0.8003 | no (+0.0017 < margin, CI overlaps) |
| Photometric jitter | 0.7988 | no |
| Atelectasis uncertain: ones → ignore | 0.7958 | no |

The log has eight rows (the baseline and seven changes). The one kept change (+0.003) has a CI overlapping the
baseline's, as does the rejected EfficientNet-B0; six non-improving experiments in a row triggered the stop rule.
Every reverted idea is in [`experiments/log.tsv`](experiments/log.tsv). Retraining the best config at the full
budget (all 212k training images, 5 epochs, 53 min on one 8 GB GPU) gave dev mean AUROC **0.8168**
[0.8117, 0.8223], up from 0.7986 at the loop budget: +0.018, about six times the loop's whole gain, so compute
mattered more than the ideas.

## Note model (optional)

Gemma 3 270M, fine-tuned with LoRA, writes an optional note from the classifier's structured output only (scores,
thresholds, refer decision, region names), never the image. A deterministic verifier checks every note; if it
fails, the templated note is shown. On 400 held-out real classifier outputs (earlier loop-budget checkpoint), the
shipped model's notes pass 95.3% [92.7, 96.9] (381/400). The verifier's allow-list comes from the model's own dev
sentences, so this partly measures style match. Correct Claude-written notes pass 0/400.

Caveats: the note adds no diagnostic information, and the verifier checks consistency, not clinical correctness.
It is an opt-in, one-time ~235 MB download (~172 MB of weights plus tokenizer and runtime), takes about 15–60 s per note on a desktop, and has not been timed on a
phone. Details: [docs/llm.md](docs/llm.md).

## Evaluation

| Set | Labels | Size | Used for |
|---|---|---|---|
| dev (5% of CheXpert train patients, seed 1337, patient-level split) | NLP-extracted | 11,224 images / 3,227 patients | experiment loop, provisional thresholds |
| CheXpert valid | 3-radiologist majority | 234 images (200 studies) | final numbers only (`export/final_valid.py`) |
| CheXlocalize test | radiologist consensus | 500 | not used: we did not obtain the test set in time |

- **Primary metric:** mean AUROC over the 5 findings, study level, with a bootstrap 95% CI.
- **Clinical metric:** the "any finding" referral operating point, targeting 95% sensitivity, reporting
  referral rate, specificity and **missed studies per 1,000**. A positive study that is not referred is
  the harm that matters most.
- **No peeking:** every shipped threshold (referral and the 5 flags) was chosen on dev before valid was scored,
  then applied unchanged. Valid was scored three times, each with the author's approval: 2026-11-24 after all
  development, 2026-11-28 after review fixes that did not touch the classifier or thresholds, and 2026-11-29 only
  to save per-study scores for the ROC plot. All three are logged in `experiments/valid_runs.log` (the first is tagged
  "provisional" because meta.json then labelled the same dev thresholds that way). What survives of each run: the
  11-24 and 11-28 `final_valid.json` outputs are both in git history (commits `436f90b` and `d05b3c1`) and differ
  only in the ONNX file size. The 11-29 run committed only its per-study scores (`valid_scores.csv`, commit
  `a0a1ba0`); its metrics output was overwritten, and that it matched rests on the author's check, not on a stored
  file. It will not be run again.

Valid is the only held-out set: 200 studies from one public set that many published models have been tuned on.
The `export/calibrate.py` docstring originally said final thresholds would come from valid. That docstring was not
changed to dev-only until 2026-11-28 (commit `d05b3c1`), four days after the first valid run. The thresholds
scored on 2026-11-24 were the dev thresholds: `experiments/valid_runs.log` records `thresholds=dev (provisional)`
for that run, and later runs scored the same thresholds with identical results. That log line is the only record
of which thresholds the first run used.

**Final results, CheXpert valid** (200 studies, 128 with at least one finding; MobileNetV3, 17.1 MB ONNX including the input gate):

| | Value [95% CI] |
|---|---|
| Mean AUROC, 5 findings | **0.865** [0.839, 0.889] |
| Per finding | Edema 0.940 · Pleural effusion 0.920 · Consolidation 0.886 · Atelectasis 0.812 · Cardiomegaly 0.765 |
| Referral sensitivity (shipped threshold, chosen on dev) | **92.2%** [86.2, 95.7]: 118 of 128 positive studies referred |
| Specificity | 65.3% (47 of 72 negative studies not referred) |
| Referral rate | 71.5% |
| Missed studies per 1,000 | **50** (10 of 200) |
| For comparison only: threshold chosen on valid itself | 95.3% sensitivity, 55.6% specificity, 77% referred, 30 missed / 1,000 (in-sample, optimistic) |

The dev-chosen threshold fell short of its 95% target on radiologist labels (92.2%, though the CI includes 95%),
because dev labels come from report text and valid labels from radiologists, and the two disagree. We report the
shortfall rather than retune on valid.

Per-finding flags (shipped thresholds, targeting 80% sensitivity on dev) on valid: consolidation 94%, edema 88%,
atelectasis 87%, pleural effusion 72%, **cardiomegaly 48%**. The cardiomegaly flag misses half of those cases.
Most are still referred through the overall score, but the heart "where to look" pointer is unreliable.
Full numbers: `experiments_results/final_valid.json`.

**Speed.** `tests/latency_bench.py`, desktop headless Edge (WASM, 4 threads, Intel i7-14650HX, two runs of 30 timed
inferences): model load about 0.5–0.7 s, median inference 16.5 ms. With the CPU throttled 4× and 6×, medians were
about 480 ms and 810 ms, a rough proxy since throttling applies unevenly to WASM threads. On a real phone (iPhone 15,
Safari, the live demo), the app's "analyzed in" figure over 14 photos had a median of 150 ms (range 72–287 ms;
[`experiments_results/phone_photos_iphone15.csv`](experiments_results/phone_photos_iphone15.csv)). That is one
phone; older and low-end Android phones are untested. Desktop raw results:
[`experiments_results/latency.json`](experiments_results/latency.json).

**Input gate** (thresholds set on dev; `experiments_results/input_gate.json`). Share of images rejected:

| Input | Rejected |
|---|---|
| Dev frontal films (1,500) | **0.27%** |
| Dev lateral films (1,000) | **100%** |
| Dev frontal films upside down (300) | **100%** |
| Dev frontal films rotated 90° (300) | **100%** |
| Dev frontal films inverted (300) | **100%** |
| Synthetic non-X-ray images (300) | **100%** |
| Dev frontal films mirrored left-right (300) | 0.3% (not detectable; see limitations) |
| Openly licensed frontal films from other hospitals (4 samples) | **0 of 4** |
| Other images (hand, knee, skull, abdomen, pelvis, foot X-rays; cat, landscape, face, document; blue rectangle) | **11 of 11** |
| Photos of a chest film, a screen and a lightbox (3) | 0 of 3 (photos pass; see below) |

The first thresholds (99% / 99.5% of dev frontal films) rejected 2 of the 4 outside films, so we loosened them to
the frontal head's boundary and the 99.9th percentile of dev distances. Those 4 films informed that choice, so this part is anecdotal.

**Photos of films (synthetic test).** Real phone photos (CheXphoto) are not available to us. `export/photo_robustness.py`
applies simulated photo artifacts to 400 dev films (one frontal image per study; dev only) and runs the shipped ONNX
and gate:

| Simulated artifact | Gate accepts | Referral AUROC | Positives no longer referred | Negatives newly referred |
|---|---|---|---|---|
| none (clean film) | 99.5% | 0.868 | n/a | n/a |
| perspective (film shot at an angle) | 96.5% | 0.836 | 3.4% | 1.0% |
| lightbox glare (strong; a stress test) | 95.5% | 0.826 | 0.7% | 5.9% |
| screen moiré | 99.8% | 0.849 | 1.7% | 4.9% |
| blur + JPEG compression | 99.5% | 0.850 | 5.0% | 10.8% |
| all combined | 95.2% | 0.792 | 2.0% | 18.6% |

The gate accepts 95–100% of these, so it does not stop them. The model degrades instead, by up to 0.08 AUROC, and
up to 5% of positive films lose their referral (blur and compression are worst for missed findings). The artifacts
are simulated, so the effect size is uncertain. Examples:
[`docs/figures/photo_examples.png`](docs/figures/photo_examples.png); numbers:
[`experiments_results/photo_robustness.json`](experiments_results/photo_robustness.json).

**Real phone photos (small test, iPhone 15).** The author photographed the six bundled sample films on a laptop
screen with an iPhone 15 through the live demo, three ways each: straight on, with the phone rotated 45°, and with the
phone's flashlight on. Photos that included the laptop around the film were rejected by the gate until they were
cropped to the film, so these results assume the user frames or crops the film. Raw scores:
[`experiments_results/phone_photos_iphone15.csv`](experiments_results/phone_photos_iphone15.csv).

| Film (decision on the original file) | Straight on | Rotated 45° | Flashlight |
|---|---|---|---|
| Normal PA (no referral) | No referral | No referral | No referral |
| Enlarged heart (refer, cardiomegaly 0.78) | Refer (0.51) | **No referral, nothing flagged** (cardiomegaly 0.10) | Closer look only (cardiomegaly 0.23) |
| Edema + enlarged heart (refer, edema 0.84) | Refer | Refer | Refer |
| Pleural effusion (refer, effusion 0.97) | Refer | Rejected by the gate | Refer |
| Subtle pneumonia (closer look, consolidation 0.06) | No referral | No referral | Refer (effusion score 0.31) |
| Lateral view (rejected) | Rejected | Rejected | Rejected |

Of the 9 photos of the three films the app refers, 6 were still referred, 1 was rejected, 1 dropped to "take a closer
look", and 1 (the enlarged heart at 45°) got no referral and no flag. That is the miss that matters, and it repeats
the synthetic finding: photos mostly lower scores, and cardiomegaly is the most fragile. All 3 normal photos stayed
unreferred, and all 3 lateral photos were rejected. This is 18 photos of 6 films on one phone: an anecdote, not a
measurement. Based on it, the start screen tells users to prefer the original image file, and otherwise to hold the
phone straight on, crop to the film and avoid flash and glare.

### Comparison with published CheXpert results (same 200 valid studies)

Irvin et al. (2019, AAAI; arXiv:1901.07031, Table 3) report five uncertainty-handling approaches on the same 200
studies. ChexLite is behind them: mean AUROC 0.865 against 0.889–0.895 per approach, and 0.906 for the best
approach per label. Cardiomegaly is furthest behind (0.765 vs 0.854).

| Model | Atelectasis | Cardiomegaly | Consolidation | Edema | Pleural effusion | Mean |
|---|---|---|---|---|---|---|
| **ChexLite (this work)** | 0.812 | 0.765 | 0.886 | 0.940 | 0.920 | **0.865** |
| U-Ones | 0.858 | 0.832 | 0.899 | 0.941 | 0.934 | 0.893 |
| U-MultiClass | 0.821 | 0.854 | 0.937 | 0.928 | 0.936 | 0.895 |
| Best per label | 0.858 | 0.854 | 0.939 | 0.941 | 0.936 | 0.906 |

U-Ignore, U-Zeros and U-SelfTrained (means 0.889, 0.889, 0.894) are in `experiments_results/clinical_metrics.json`.
Best-per-label is chosen after seeing the results, so it is optimistic. The published rows are ensembles of 30
DenseNet-121 checkpoints; ChexLite is one ~17 MB MobileNetV3-Large. Per-label AUROC uncertainty is roughly
±0.02 to 0.05, so the direction of these gaps is clearer than their size. The paper's radiologist operating points
come from a 500-study test set we lack, so the ROC plot shows none.

![ROC curves on CheXpert valid](docs/figures/roc_valid.png)

*ROC curves for the five findings and the referral (any-finding) score on CheXpert valid. Shipped operating
points are marked. Made by `export/plot_roc.py` from per-study scores in `experiments_results/valid_scores.csv`,
joined with licensed labels that are not committed.*

**Reproducing without training.** `export/onnx_eval.py` scores any split with the shipped `app/model/chexlite.onnx`
(the app's preprocessing, onnxruntime on CPU) through the same frozen eval code, so valid numbers can be reproduced
with CheXpert access and no retraining. On dev, the ONNX and PyTorch checkpoint agree: mean AUROC 0.8168 for both,
per-finding AUROCs within 0.0001, and the referral counts differ by 3 positive and 3 negative studies out of 8,319
(scores within rounding of the threshold; [`experiments_results/onnx_dev_parity.json`](experiments_results/onnx_dev_parity.json),
made by `tests/onnx_dev_parity.py`). So the published file is
the evaluated model. We have not run it on valid, to avoid a fourth valid run; this dev parity is the evidence
that the ONNX path reproduces the valid numbers.

## Who benefits, and who could be harmed

- **Benefits:** a clinician without radiology support gets a consistent second look, a pointer to where to look,
  and a referral prompt tuned to miss few positives.
- **False reassurance** is the main harm: 10 of 57 unreferred studies had a finding, and 10 of 128 positive studies
  were missed (see the numbers section). A "no referral" is never an all-clear. The app says it "doesn't rule out disease", and says it
  screens for five findings only. It is silent on pneumothorax, nodules, TB, fractures, lines and tubes, and everything else.
- **Over-referral:** a high-sensitivity operating point means many referrals, which costs radiologist time.
- **Automation bias:** the heatmap shows where the model looked, not proof of a finding; the note comes from the
  model's own output, so it cannot be more correct than the classifier.
- **Population shift:** CheXpert comes from one US academic hospital (Stanford). Film quality, patient mix and
  prevalence (e.g. TB) at target clinics may differ, and performance there is unknown until measured locally.

## Limitations

- Training labels are NLP-extracted from reports and noisy. Only the 200-study valid set has radiologist labels,
  so the final CIs are wide, and there is no external test set.
- No clinician has reviewed the app, and there have been no user interviews yet.
- Heatmaps are coarse (7×7 Grad-CAM) and not validated against radiologist segmentations.
- Real phone photos were tried only in an 18-photo test on one iPhone; a tilted photo missed an enlarged heart, and the gate does not protect against photo artifacts (see Photos).
- An openly licensed film showing near-complete opacification of the left hemithorax, with the mediastinum pulled
  to that side (consistent with collapse of the left lung; Wikimedia Commons
  [`ZP atelektaza (13).jpg`](https://commons.wikimedia.org/wiki/File:ZP_atelektaza_(13).jpg)), got only "Take a
  closer look": atelectasis 0.28, just over its flag threshold, and the overall score under the referral line. A
  severe, obvious finding was not referred. It is one film, found while screening 58 Commons films for a borderline
  sample, and is not radiologist-labelled, but it shows the model can underrate large, whole-lung changes.
- The input gate can't detect a mirrored film, and it wrongly rejects about 0.3% of real frontal films, telling
  the user to get a radiologist read.
- Heatmaps can land on burned-in text markers (one "LT" marker on a lateral film, now rejected by the gate). Treat the heatmap as a pointer, not evidence.

## Reproduce

**Fastest checks, no data needed (about a minute, Node 18+):**

```bash
node tests/test_resize.mjs     # browser preprocessing is byte-identical to Pillow (7/7 cases)
node llm/test_parity.mjs       # the app's note verifier and the Python verifier agree (4,714 cases)
# Try the app: serve app/ over http (e.g. python -m http.server -d app 8000) and open http://localhost:8000
```

**Reproduce the numbers from the shipped model, no training** (needs CheXpert-v1.0-small, which requires
accepting Stanford AIMI's research-use agreement):

```bash
pip install -r requirements.txt -r requirements-export.txt
# Download CheXpert-v1.0-small into data/chexpert/
python eval/split.py                          # rebuilds the patient-level split (seeded)
git diff --exit-code --ignore-cr-at-eol eval/MANIFEST.json   # no diff = the same split the author used
python export/onnx_eval.py --split dev        # scores the shipped app/model/chexlite.onnx on dev
git diff --ignore-cr-at-eol experiments_results/onnx_dev.json   # no metric changes = reproduced
```

Scoring valid (`--split valid`) reproduces the headline numbers. It is logged to `experiments/valid_runs.log`;
the author has stopped running it, but you can.

**Full pipeline, training included.** Everything runs from this one checkout: put CheXpert-v1.0-small under `data/chexpert/` (gitignored); scripts find
`src/`, `eval/`, the data and `checkpoints/` here (`CHEXLITE_MAIN` or `--main` can point elsewhere; without data here they fall back to a sibling `../chexlite`, the author's layout). Pinned
dependencies: `requirements.txt` (classifier), `requirements-llm.txt` (note model), `requirements-export.txt` (ONNX export and evaluation).

```bash
pip install -r requirements.txt
# Download CheXpert-v1.0-small (Stanford AIMI) into data/chexpert/
python eval/split.py                          # patient-level split + eval/MANIFEST.json
python src/train.py --full                    # final model
python export/export_onnx.py && python export/calibrate.py --split dev   # thresholds come from dev only
python export/final_valid.py                  # valid evaluation of those thresholds (run only with the human's approval; logged)
python export/onnx_eval.py --split valid      # or: reproduce the valid numbers from the shipped ONNX, no training (logged)
python export/photo_robustness.py             # synthetic photo-of-film test on dev
# Note model
python llm/make_pairs.py && python llm/finetune.py && python llm/grpo.py
python llm/real_facts.py --n 400 --seed 1 --exclude llm/data/real_facts.jsonl --out llm/data/real_facts_heldout.jsonl
python llm/eval_llm.py --model llm/runs/gemma270m-grpo --facts llm/data/real_facts_heldout.jsonl
python export/input_gate.py                   # frontal-film gate baked into app/model/chexlite.onnx
node tests/test_resize.mjs && node llm/test_parity.mjs   # preprocessing and verifier twins
python tests/browser_parity.py ref && python tests/parity_server.py   # then open tests/parity.html
python llm/real_facts.py --n 1500 --seed 2 --exclude llm/data/real_facts.jsonl llm/data/real_facts_heldout.jsonl --out llm/data/real_facts_dev2.jsonl
head -1200 llm/data/real_facts_dev2.jsonl > llm/data/dev2_train.jsonl; tail -300 llm/data/real_facts_dev2.jsonl > llm/data/dev2_select.jsonl
python llm/qat.py --out llm/runs/gemma270m-qat   # quantization-aware fine-tuning
PYTHONNOUSERSITE=1 python llm/export_browser.py --model llm/runs/gemma270m-qat/model --facts llm/data/real_facts_heldout.jsonl --verify-n 400
# App: serve app/ over http(s) and open index.html
```

## Another month

CheXlocalize test, CheXphoto robustness, an int8 image model, a reader study with clinicians, and local
recalibration on a labeled sample from a target clinic.

## Attribution

- CheXpert: Irvin et al., AAAI 2019, Stanford AIMI (research use agreement). No CheXpert images or labels are in
  this repository; trained weights are published for the demo.
- CheXlocalize: Saporta et al., Nature Machine Intelligence 2022. CheXphoto: Phillips et al., 2020.
- Gemma 3 270M: Google, used under the Gemma Terms of Use.
- Synthetic training notes partly written by Claude (Anthropic) and filtered by our verifier.
- timm, PyTorch, ONNX Runtime and ONNX Runtime Web (MIT), transformers.js (Apache-2.0); see `app/vendor/NOTICE.md`.
