# ChexLite

> Status: work in progress for the AI for Medicine Global Student Hackathon (due 2026-12-04).

**Problem and user.** Many clinics that take chest X-rays have no radiologist on site, so films wait days for a remote read or are read by a GP, clinical officer or nurse. The question at the point of care is often whether a film needs a radiologist, and where to look.

**What the app does.** ChexLite is an offline second look for that clinician. A 17 MB MobileNetV3 model runs in the browser with no server. It scores five CheXpert findings (atelectasis, cardiomegaly, consolidation, edema, pleural effusion), shows a heatmap and region for each, and recommends referral or not. It is a triage aid, not a diagnosis. An optional on-device note model writes a short note, shown only if a deterministic verifier finds it consistent with the model output.

**Headline result.** On 200 CheXpert valid studies, mean AUROC is 0.865 [0.839–0.889]. With the referral threshold frozen on dev, referral sensitivity is 92.2% [86.2–95.7] (118 of 128 positive studies), specificity 65.3%, and referral rate 71.5%. Sensitivity is below the 95% target; we report that rather than retune on valid.

**Biggest limitations.** Valid is the only held-out set (200 studies, wide CIs). Training labels come from report text. The cardiomegaly flag catches 48% of cardiomegaly cases, and heatmaps are coarse. Training data come from one US hospital. The tool says nothing about TB or any finding beyond the five. Timings are from a desktop browser; no real phone has been measured.

**Demo:** [live demo](https://andrewlee23023-maker.github.io/CheXLite/)

**Video:** _link to be added_

## What the numbers mean for a clinic

At the shipped threshold, the negative predictive value (NPV) on valid is **82.5%** (95% CI 70.6–90.2). Of 200 studies, 57 got "no referral", and 10 of those had a finding: about 1 in 6. Compared with referring everyone, ChexLite cuts referrals by 28.5% (71.5% referred) at the cost of 10 missed studies per 200 (50 per 1,000).

Those figures depend on prevalence. Valid is 64% positive, an enriched academic set. The table holds sensitivity and specificity fixed at their valid values:

| Prevalence | Referred per 1,000 | Missed per 1,000 | NPV |
|---|---|---|---|
| 5% | 376 | 4 | 99.4% |
| 10% | 405 | 8 | 98.7% |
| 20% | 462 | 16 | 97.1% |
| 30% | 520 | 23 | 95.1% |
| 64% (valid) | 715 | 50 | 82.5% |

This assumes sensitivity and specificity transfer unchanged across prevalence. They probably do not: they depend on case mix (subtle or obvious findings, who is referred), so this is arithmetic, not a forecast. Sweep, baselines and code: [`experiments_results/clinical_metrics.json`](experiments_results/clinical_metrics.json), [`export/clinical_metrics.py`](export/clinical_metrics.py).

## AI assistance disclosure

Claude Code (Anthropic's Claude models: an Opus orchestrator with Haiku subagents) wrote most of the code, this README and the docs. Claude also ran the experiment loop (analyst, experimenter and auditor agents in `.claude/agents/`, protocol in `CLAUDE.md`), generated the Claude-written training notes for the note model, and performed the "external review" and "judge review" rounds, which were AI reviews by Claude (`JUDGE_REVIEW_round1.md`, `JUDGE_REVIEW.md`), and the round-3 AI judge review that the latest changes respond to (`JUDGE_REVIEW_round3.md`). The human author chose the problem, set the protocol and rules (frozen eval, dev-only thresholds, valid runs only with the human's explicit approval), reviewed and approved the work, and decided what shipped.

## Problem and who has it
Many clinics that take chest X-rays have no radiologist on site. Films are read by a GP, clinical
officer or nurse, or wait days for a remote read. The question at the point of care is usually not
"what is the diagnosis" but **"does this film need a radiologist, and where should I look?"**

ChexLite answers that question for five findings: atelectasis, cardiomegaly, consolidation, edema and
pleural effusion (the CheXpert competition labels). It is a triage aid, not a diagnosis, and a
radiologist can always be consulted later. It is sized for phone-class hardware (17 MB model) and needs no connectivity:
the image model is 17 MB and runs on the CPU in the browser. No phone has been measured yet.

## What the clinician sees
**Try it:** [live demo](https://andrewlee23023-maker.github.io/CheXLite/) · sample films:
[normal](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/normal-pa.jpg),
[enlarged heart](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/cardiomegaly.jpg),
[edema + enlarged heart](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/heart-failure.jpg),
[pleural effusion](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/left-effusion.jpg),
[lateral view (rejected)](https://andrewlee23023-maker.github.io/CheXLite/?img=samples/lateral-view.jpg).
The samples are openly licensed films from Wikimedia Commons, not CheXpert (`app/samples/ATTRIBUTION.md`).
On the pleural effusion sample the score is right (0.97) but the heatmap and region name point to the
central middle chest, not the left base where the effusion is. The app says so in a caption under that
sample rather than hiding it: heatmaps are coarse pointers, not outlines.

0. **Input check:** if the image doesn't look like a frontal chest X-ray (a lateral view, another body
   part, a photo, a blank image), the app says so and shows no result.
1. **Decision:** "Refer to a radiologist" or "No referral suggested", with the any-finding score and
   threshold. If a finding is flagged but the overall score stays below the referral threshold, the
   title says "Take a closer look".
2. **Findings:** a score bar for each label, with the flag threshold at the bar's midpoint.
3. **Where to look:** a Grad-CAM heatmap per finding, computed inside the ONNX graph, plus a plain
   region name ("left lower zone").
4. **Note:** a templated note by default. Opt in to on-device AI notes (one-time ~170 MB download), and
   the app shows the AI note **only if** the deterministic verifier finds it consistent with the model
   output. Otherwise the template stays.

## Method
**Image model.** `mobilenetv3_large_100` (ImageNet-pretrained, timm), 224 px, 5 sigmoid outputs, trained
on CheXpert-v1.0-small. Uncertain labels follow the CheXpert paper's per-label policy (U-ones for
atelectasis, edema and effusion; U-zeros for consolidation), except cardiomegaly, where uncertain labels
are ignored. The dev experiment loop kept that change (below). Studies are scored by the maximum over their
images. Export: ONNX, ~17 MB fp32, with an analytic Grad-CAM head checked against autograd
(max probability difference 4e-7).

**The app computes what was evaluated.** The browser reproduces the training preprocessing exactly:
`app/preprocess.js` ports PIL's grayscale conversion and antialiased bilinear resize, including its
fixed-point arithmetic, and `tests/test_resize.mjs` checks it byte for byte against Pillow. On 300 dev
films, the app's probabilities match the Python pipeline to within 1e-5, with 0 flag and 0 referral
changes (`tests/browser_parity.py`, `experiments_results/browser_parity.json`). An AI review (Claude) found
that the earlier canvas resize changed at least one flag on 21% of films; we reproduced that (62/300 films,
6 referral changes) before fixing it. So the valid numbers below describe what a clinician sees.

**Input gate** (`export/input_gate.py`). Two small heads on the classifier's own pooled features, baked
into the ONNX file: a logistic "standard frontal film or not" head (trained on frontal vs. lateral films
from the training split, plus upside-down, rotated and inverted frontal films and synthetic non-X-ray
images), and a Mahalanobis distance to frontal training films (top 64 principal components). The
classifier's outputs are unchanged.

**Experiment loop (used for eval hygiene).** An Opus orchestrator runs one experiment per iteration, with
Haiku subagents: an analyst proposes ideas, an experimenter edits `src/` and trains, and an auditor checks
the diff for leakage or rule-breaking. `scripts/ratchet.py` evaluates on the dev split and keeps the commit
only if mean AUROC beats the best by at least 0.002; otherwise it `git reset`s. The main value was the
scaffolding: the evaluation code is frozen (tag `eval-frozen`, sha256 manifest), checked for tampering
before every run, and agents are instructed never to edit `eval/` or touch valid/test, and the auditor agent checks each commit for it. Each experiment uses the
same frozen compute budget (`eval/budget.yaml`: 40k images, 2 epochs).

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

The log has eight rows: the baseline and seven changes. One change was kept (cardiomegaly uncertain zeros
to ignore, +0.003 over the baseline), and its CI overlaps the baseline's, as does the rejected EfficientNet-B0
(+0.0017). Six non-improving experiments in a row triggered the stop rule. The full log, including every
reverted idea, is [`experiments/log.tsv`](experiments/log.tsv). The final model is the best config retrained
once at the full budget (all 212k training images, 5 epochs, 53 min on one 8 GB GPU): dev mean AUROC
**0.8168** [0.8117, 0.8223], up from 0.7986 for the same config at the loop budget. That +0.018 is about six
times the loop's whole gain over its baseline, so compute mattered more than the ideas.

## Note model (optional)

Gemma 3 270M, fine-tuned with LoRA, writes an optional note from the classifier's structured output only: scores, thresholds, refer decision and region names. It never sees the image. Every note is checked by a deterministic verifier; if the note fails, the app shows the templated note. On 400 held-out real classifier outputs (from the earlier loop-budget checkpoint), the shipped model's notes pass the verifier 95.3% [92.7, 96.9] (381/400). The verifier is an allow-list built from the model's own dev sentences, so this pass rate partly measures style match. Correct Claude-written notes pass 0/400.

Caveats: the note adds no diagnostic information, and the verifier checks consistency, not clinical correctness. It is an opt-in, one-time ~170 MB download and takes about 15–60 s per note on a desktop; it has not been timed on a phone. The template is shown immediately and replaced only if the note passes.

Training, quantization, verifier versions and timing details: [docs/llm.md](docs/llm.md).

## Evaluation
| Set | Labels | Size | Used for |
|---|---|---|---|
| dev (5% of CheXpert train patients, seed 1337, patient-level split) | NLP-extracted | 11,224 images / 3,227 patients | experiment loop, provisional thresholds |
| CheXpert valid | 3-radiologist majority | 234 images (200 studies) | final numbers only (`export/final_valid.py`) |
| CheXlocalize test | radiologist consensus | 500 | not used: we did not obtain the test set in time |

- **Primary metric:** mean AUROC over the 5 findings, study level, with a bootstrap 95% CI.
- **Clinical metric:** the "any finding" referral operating point, targeting 95% sensitivity, reporting
  referral rate, specificity and **missed studies per 1,000**. The harm that matters most is a positive
  study that is not referred.
- **No peeking:** every threshold the app ships (referral and the 5 flag thresholds) was chosen on dev
  before valid was scored, then applied to valid unchanged. Valid was scored on 2026-11-24, after all development (the log tags that run "provisional" because meta.json then labelled its thresholds `dev (provisional)`; the threshold values were the same ones shipped). It was re-run on 2026-11-28 after review fixes that did not touch the classifier or thresholds (dev-only calibration, verifier, UI), and again on 2026-11-29 only to save per-study scores for the ROC plot, with the human's approval. Every metric was identical in all three runs (the committed `final_valid.json` from 2026-11-24 and 2026-11-28 differ only in the ONNX file size); all three are logged in `experiments/valid_runs.log`.

Valid is the only held-out set: 200 studies, from one public set that many published models have been tuned and reported on. The referral sensitivity CI is 86–96%. CheXlocalize test was planned as an independent set and was never obtained. An earlier version of `export/calibrate.py`'s docstring planned to take final thresholds from valid; that was changed to dev-only before valid was scored.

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

The dev-chosen threshold fell short of its 95% target on radiologist labels (92.2%, though the CI
includes 95%). Dev labels come from report text and valid labels from radiologists, and the two disagree.
We report the shortfall rather than retune on valid. A real deployment should recalibrate on a small
labeled local sample.

Per-finding flags (shipped thresholds, targeting 80% sensitivity on dev) on valid: sensitivity
consolidation 94%, edema 88%, atelectasis 87%, pleural effusion 72%, **cardiomegaly 48%**. The
cardiomegaly flag misses half of the cardiomegaly cases at its threshold. Most of those studies are
still referred through the overall score, but the "where to look" pointer for the heart is unreliable.
Full numbers: `experiments_results/final_valid.json`.

**Speed.** Measured with `tests/latency_bench.py` in desktop headless Edge (WASM, 4 threads, Intel i7-14650HX,
two runs of 30 timed inferences each). Model load took about 0.5–0.7 s, and the median inference was
16.5 ms. With the CPU throttled 4× and 6×, medians were about 480 ms and 810 ms. Throttling is a rough proxy,
because it applies unevenly to WASM threads. No real phone has been measured, so "phone-sized" refers to
size (17.1 MB ONNX), not to measured phone speed. Rerun the benchmark on a real device before claiming more.
Raw results: [`experiments_results/latency.json`](experiments_results/latency.json).

**Input gate** (thresholds set on dev; `experiments_results/input_gate.json`). Share of images rejected:

| Input | First thresholds (99% / 99.5% of dev frontal) | Shipped thresholds |
|---|---|---|
| Dev frontal films (1,500) | 1.4% | **0.27%** |
| Dev lateral films (1,000) | 100% | **100%** |
| Dev frontal films upside down / rotated 90° / gray levels inverted (300 each) | 100% | **100%** |
| Synthetic non-X-ray images (300) | 100% | **100%** |
| Dev frontal films mirrored left-right (300) | 2% | 0.3% (not detectable; see limitations) |
| Openly licensed frontal films from other hospitals (4 samples) | 2 of 4 rejected | **0 of 4** |
| Other images (hand, knee, skull, abdomen, pelvis, foot X-rays; cat, landscape, face, document; blue rectangle) | 11 of 11 | **11 of 11** |

How the thresholds were chosen, honestly: the first version accepted 99% (frontal head) and 99.5%
(distance) of dev frontal films, and rejected two of the four frontal sample films from other
hospitals. A clinic's films come from "other hospitals" too, so we moved the frontal head to its
decision boundary and the distance to the 99.9th percentile of dev frontal films. Everything else stayed
rejected. The four sample films informed this choice, so they are not an independent test of it.

This gate evaluation is anecdotal: 4 outside frontal films and 11 other images. The thresholds were tuned
with those 4 films. Photos of films, the realistic input for this user, pass through the gate with no accuracy test at all
(all three we tried were accepted: two photos of films and one photo of a screen).

### Comparison with published CheXpert results (same 200 valid studies)

Irvin et al. (2019, AAAI; arXiv:1901.07031, Table 3, validation set) report five uncertainty-handling
approaches on the same 200-study validation set. ChexLite is behind them: mean AUROC 0.865 against
0.889–0.895 for each approach, and 0.906 for the best approach per label. Edema is the only label where it
is level with the best. Cardiomegaly is furthest behind (0.765 vs 0.854).

| Model | Atelectasis | Cardiomegaly | Consolidation | Edema | Pleural effusion | Mean |
|---|---|---|---|---|---|---|
| **ChexLite (this work)** | 0.812 | 0.765 | 0.886 | 0.940 | 0.920 | **0.865** |
| U-Ignore | 0.818 | 0.828 | 0.938 | 0.934 | 0.928 | 0.889 |
| U-Zeros | 0.811 | 0.840 | 0.932 | 0.929 | 0.931 | 0.889 |
| U-Ones | 0.858 | 0.832 | 0.899 | 0.941 | 0.934 | 0.893 |
| U-SelfTrained | 0.833 | 0.831 | 0.939 | 0.935 | 0.932 | 0.894 |
| U-MultiClass | 0.821 | 0.854 | 0.937 | 0.928 | 0.936 | 0.895 |
| Best per label | 0.858 | 0.854 | 0.939 | 0.941 | 0.936 | 0.906 |

The best-per-label row takes the maximum over the five approaches for each label, chosen after seeing the
results, so it is optimistic. The published rows are ensembles of 30 DenseNet-121 checkpoints; ChexLite is
a single ~17 MB MobileNetV3-Large. With 200 studies, per-label AUROC uncertainty is roughly ±0.02 to 0.05,
so the direction of these gaps is clearer than their size. The paper's radiologist operating points come
from its 500-study test set, which we do not have, so the ROC plot below shows no radiologist points.

![ROC curves on CheXpert valid](docs/figures/roc_valid.png)

*ROC curves for the five findings and the referral (any-finding) score on CheXpert valid. Shipped operating
points are marked. Made by `export/plot_roc.py` from per-study scores in `experiments_results/valid_scores.csv`,
joined with labels that are not committed because they are licensed.*

## Who benefits, and who could be harmed
- **Benefits:** a clinician without radiology support gets a consistent second look, a pointer to where
  to look, and a referral prompt tuned to miss few positives.
- **False reassurance** is the main harm. On valid, 10 of 128 positive studies (about 1 in 13) were
  not referred at the shipped threshold. The app says so, and it says it screens for five findings only. It
  is silent on pneumothorax, nodules, TB, fractures, lines and tubes, and everything else.
- **Over-referral:** a high-sensitivity operating point means many referrals, which costs radiologist time.
- **Automation bias:** the heatmap shows where the model looked, not proof of a finding. The note is
  generated from the model's own output, so it can never be more correct than the classifier.
- **Population shift:** CheXpert comes from one US academic hospital (Stanford). Film quality, patient
  mix and disease prevalence (e.g. TB) in the target clinics differ. Performance there is unknown until
  measured locally.

## Limitations
- Training labels are NLP-extracted from reports and noisy. Only the 200-study valid set has radiologist
  labels, so the final CIs are wide.
- The final numbers are on CheXpert valid (200 studies), scored after all development and re-run twice with
  identical results (see above). There is no external test set, and the CIs are wide.
- No clinician has reviewed the app, and there have been no user interviews yet.
- The model was trained on patients from one US academic hospital, but the tool is pitched at low-resource
  clinics, where TB matters most. It says nothing about TB.
- The cardiomegaly flag is weak (48% sensitivity at its threshold on valid).
- Heatmaps are coarse (7×7 Grad-CAM) and not validated against radiologist segmentations; that would
  need CheXlocalize.
- Phone photos of films (CheXphoto) are not evaluated yet. The input gate lets the three photos we tried
  (two of films, one of a screen) through (they are chest X-rays), so it does not protect against photo artifacts.
- The input gate can't detect a mirrored film (it looks like a normal film with the heart on the right),
  and it wrongly rejects about 0.3% of real frontal films, telling the user to get a radiologist read.
- Heatmaps can land on burned-in text markers (one "LT" marker on a lateral film, now rejected by the gate).
  Treat the heatmap as a pointer, not evidence.

## Reproduce
The training and export scripts find the training checkout (branch `loop/2026-11-24`, which holds `src/`, `eval/` and the CheXpert data) through the `CHEXLITE_MAIN` environment variable or the `--main` flag. Without either, they use a sibling `../chexlite` folder. Pinned dependencies are in `requirements.txt` (classifier), `requirements-llm.txt` (note model) and `requirements-export.txt` (ONNX export and evaluation).

```bash
pip install -r requirements.txt
# Download CheXpert-v1.0-small (Stanford AIMI) into data/chexpert/
python eval/split.py                          # patient-level split + eval/MANIFEST.json
python src/train.py --full                    # final model
python export/export_onnx.py && python export/calibrate.py --split dev   # thresholds come from dev only
python export/final_valid.py                  # valid evaluation of those thresholds (run only with the human's approval; logged)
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
PYTHONNOUSERSITE=1 .venv-export/Scripts/python llm/export_browser.py --model llm/runs/gemma270m-qat/model --facts llm/data/real_facts_heldout.jsonl --verify-n 400
# App: serve app/ over http(s) and open index.html
```


## Another month
CheXlocalize test (localization quality of the heatmaps and the final held-out numbers), CheXphoto
robustness, int8 image model, a reader study with clinicians, and local recalibration on a small labeled
sample from a target clinic.

## Attribution
- CheXpert: Irvin et al., AAAI 2019, Stanford AIMI (research use agreement). No CheXpert images or labels
  are in this repository; trained weights are published for the demo.
- CheXlocalize: Saporta et al., Nature Machine Intelligence 2022. CheXphoto: Phillips et al., 2020.
- Gemma 3 270M: Google, used under the Gemma Terms of Use.
- Synthetic training notes partly written by Claude (Anthropic) and filtered by our verifier.
- timm, PyTorch, ONNX Runtime and ONNX Runtime Web (MIT), transformers.js (Apache-2.0); see `app/vendor/NOTICE.md`.
