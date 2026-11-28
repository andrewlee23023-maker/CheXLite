# ChexLite

An offline chest X-ray second look for clinics without a radiologist. A phone-sized image model
(MobileNetV3, 17 MB) flags five findings, highlights where to look, and recommends whether to refer
the study to a radiologist. An optional 270M-parameter language model, running on the device, turns
that output into a short note. Every note is checked against the model output before it is shown.
Everything runs in the browser with no server, and it keeps working offline after the first visit.

> Status: work in progress for the AI for Medicine Global Student Hackathon (due 2026-12-04).

## Problem and who has it
Many clinics that take chest X-rays have no radiologist on site. Films are read by a GP, clinical
officer or nurse, or wait days for a remote read. The question at the point of care is usually not
"what is the diagnosis" but **"does this film need a radiologist, and where should I look?"**

ChexLite answers that question for five findings: atelectasis, cardiomegaly, consolidation, edema and
pleural effusion (the CheXpert competition labels). It is a triage aid, not a diagnosis, and a
radiologist can always be consulted later. It is built for phone-level hardware with no connectivity:
the image model is 17 MB and runs on the CPU in the browser.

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
are ignored. The experiment loop found that change (below). Studies are scored by the maximum over their
images. Export: ONNX, ~17 MB fp32, with an analytic Grad-CAM head checked against autograd
(max probability difference 4e-7).

**The app computes what was evaluated.** The browser reproduces the training preprocessing exactly:
`app/preprocess.js` ports PIL's grayscale conversion and antialiased bilinear resize, including its
fixed-point arithmetic, and `tests/test_resize.mjs` checks it byte for byte against Pillow. On 300 dev
films, the app's probabilities match the Python pipeline to within 1e-5, with 0 flag and 0 referral
changes (`tests/browser_parity.py`, `experiments_results/browser_parity.json`). An external review found
that the earlier canvas resize changed at least one flag on 21% of films; we reproduced that (62/300 films,
6 referral changes) before fixing it. So the valid numbers below describe what a clinician sees.

**Input gate** (`export/input_gate.py`). Two small heads on the classifier's own pooled features, baked
into the ONNX file: a logistic "standard frontal film or not" head (trained on frontal vs. lateral films
from the training split, plus upside-down, rotated and inverted frontal films and synthetic non-X-ray
images), and a Mahalanobis distance to frontal training films (top 64 principal components). The
classifier's outputs are unchanged.

**Self-improving experiment loop.** An Opus orchestrator runs one experiment per iteration, with Haiku
subagents: an analyst proposes hypotheses, an experimenter edits `src/` and trains, and an auditor
checks the diff for leakage or rule-breaking. `scripts/ratchet.py` evaluates on the dev split and keeps
the commit only if mean AUROC beats the best by at least 0.002. Otherwise it `git reset`s. Each
experiment uses the same frozen compute budget (`eval/budget.yaml`: 40k images, 2 epochs), so gains come
from ideas, not from training longer. The evaluation code is frozen: tag `eval-frozen`, sha256 manifest,
tamper check before every run, and deny rules that stop agents editing `eval/` or touching valid/test.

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

Six non-improving experiments in a row triggered the loop's stop rule. The full log, including every
reverted idea, is `experiments/log.tsv` on the loop branch, where the git history alternates `exp:` and
`log:` commits. The final model is the best config retrained once at the full budget (all 212k training
images, 5 epochs, 53 min on one 8 GB GPU): dev mean AUROC **0.8168** [0.8117, 0.8223], up from 0.7986
for the same config at the loop budget.

**Note model.** Gemma 3 270M (instruction-tuned), LoRA fine-tuned to write a note from the classifier's
structured output only (scores, thresholds, refer decision, region names). It never sees the image.
- *Training data:* 3,000 template and paraphrase notes, plus 1,454 Claude (Opus) notes from 1,500
  requested. All were filtered by the verifier the app used at the time (Claude's pass rate was 96.9%,
  costing $3.71).
- *SFT:* 2 epochs, loss on note tokens only. Validation loss went from 3.97 to 0.23.
- *GRPO:* on top of SFT. The reward is the verifier of the time (+1 for pass, −0.25 per violated rule), with a
  KL penalty against the SFT model. Prompts come from a rebalanced synthetic sampler covering the cases
  SFT got wrong: 4–5 flags, and flagged but not referred.
- *Quantization-aware fine-tuning:* LoRA trained through the exact 4-bit rounding of the export, on the
  full-precision model's own verified notes for 1,200 real classifier outputs on new dev images plus
  2,000 synthetic prompts (see below).
- *Export:* ONNX, 4-bit weights (MatMulNBits, block 32). The output layer keeps only the 453 tokens the
  note model was trained on, at full precision (see below). Files are under 90 MB so GitHub Pages can serve them.
  It runs in transformers.js on WebGPU when available, otherwise multithreaded WASM.

**Faithfulness verifier, version 3: an allow-list** (`app/note.js`, twin in `llm/note_rules.py`; the two
agree on all 4,714 test vectors in `llm/rule_vectors.json`, checked in CI). The notes are formulaic, so
instead of listing what a note must not say, the verifier lists the only sentences it may say: 27 sentence
patterns (`SENTENCE_PATTERNS`) covering the referral sentence, `<finding> flagged (score N): check <region>`
and its variants, the not-flagged list, and the disclaimers. They were built from the sentences the note
model writes on dev cases plus the template's own. A note passes only if:
- **every sentence matches a pattern in full.** Any other sentence, however it is worded, fails the note;
- each slot matches the model output: a finding in a "flagged" sentence was flagged, with its own score and
  its own region; every finding in a "not flagged" list was not flagged; the overall score and referral
  threshold are the real ones;
- the referral sentences agree with the decision (and "none of the findings crossed its threshold" or
  "review the highlighted areas" only appear when that is true);
- every flagged finding is reported, and the note has at most 120 words.

**A second safety layer: the output vocabulary.** The shipped note model can only emit the 453 tokens kept
in its output layer (`restrict_lm_head` in `llm/export_browser.py`; every other token is set to -1e9). Of 16
unsafe notes an external reviewer wrote to get past version 2, 9 cannot be produced at all ("clearly",
"congestion", "artifact", "large", "centimetres", "worry", …). The other 7 can, and version 2 passed them;
version 3 rejects all 7 ("The model did not flag edema, which is present", "Refer to a radiologist only if
symptoms persist", "This finding is not important", …).

How the rules got here. Version 1 was a deny-list; a first external review got six unsafe notes past it.
Version 2 hardened the deny-list (negation scope, location and number checks, banned words); a second review
got the 7 notes above past it. Every one of those notes is now a test vector with a fixed expected verdict
(`llm/adversarial_notes.py`). Version 2 is kept as `verify_v2`, because the training scripts (SFT data
filter, GRPO reward, QAT targets) used it.

What the switch cost and caught:
- *Held-out 400, shipped model* (scored once from the saved notes, `llm/score_shipped.py`): 381/400 under
  versions 1, 2 and 3 alike; no verdict changed.
- *Dev, full-precision model, 1,197 notes*: version 2 passed 1,196, version 3 passes 1,179. All 17 it
  newly rejects quote the wrong referral threshold (atelectasis's 0.27 instead of 0.29), an error version 2
  missed because 0.27 is a real number from the model output.
- *Corrupted template notes* (changed referral, invented or dropped finding, changed score, wrong region,
  extra condition, percentage, reassurance, treatment, extra numbers, anatomy words): 100% caught for every
  type (version 2: 93% of changed scores, 95% of wrong percentages).
- *The cost:* the grammar fits this model's phrasing. Correct notes in other styles now fail: 53/300
  synthetic paraphrases and 0/400 Claude-written training notes pass. In the app that just means the
  template is shown. A retrained note model would need its sentences added to the list.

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
  before valid was scored, then applied to valid unchanged. Valid was first scored once, after all development (2026-11-24). It was re-run once on 2026-11-28 after review fixes that did not touch the classifier or thresholds (dev-only calibration, verifier, UI); every metric was identical. Both runs are logged in the main checkout's `experiments/valid_runs.log` (not tracked).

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

Reference point, not a target: the CheXpert paper (Irvin et al. 2019) reports three radiologists' operating
points on these same valid labels.

**Note model faithfulness** (share of notes the app would actually show; Wilson 95% CI). Real
classifier outputs come from frontal dev images the classifier never trained on.

| Note writer | Set | Verifier pass |
|---|---|---|
| Template | any | 100% by construction |
| Gemma 270M, no fine-tune (rules in the prompt) | real outputs, 400 | 0.0% [0, 0.95] |
| Gemma 270M, SFT | real outputs, 400 (inspected during development) | 92.0% [88.9, 94.3] |
| Gemma 270M, SFT | **held-out** 400 (different dev images, never inspected) | 90.0% [86.7, 92.6] |
| Gemma 270M, SFT + GRPO | real outputs, 400 (inspected) | 100% [99.0, 100] |
| Gemma 270M, SFT + GRPO | **held-out** 400 | **100% [99.0, 100]** |
| Earlier ONNX: 4-bit body, 4-bit lm_head (274 MB) | held-out, first 60 | 73.3% |
| Previous ONNX: 4-bit body, 8-bit lm_head, full vocab (357 MB) | held-out 400, greedy, ONNX Runtime | 96.5% [94.2, 97.9] (386/400) |
| Small-vocab ONNX: 4-bit body, fp32 lm_head over 453 note tokens (172 MB) | held-out 400, greedy, ONNX Runtime | 93.8% [90.9, 95.7] (375/400) |
| **Shipped ONNX**: same, after quantization-aware fine-tuning (172 MB) | held-out 400, greedy, ONNX Runtime | **95.3% [92.7, 96.9]** (381/400) |
| Shipped ONNX, scored with verifier version 2 (stricter deny-list) | held-out 400 | **95.3%** (381/400; no note newly rejected) |
| Shipped ONNX, scored with verifier version 3 (allow-list, the app's) | held-out 400 | **95.3%** (381/400; no verdict changed) |

How we got here, honestly: the SFT model's failures on the first real set were concentrated in cases the
synthetic sampler rarely produced (4–5 flags: 25% of real outputs vs 5% of synthetic; flagged but not
referred). We changed only the GRPO prompt sampler in response, then measured on a second set of 400 dev
images that had not been looked at. GRPO's cost is style diversity: notes are faithful but formulaic
(3 distinct opening sentences across 40 sampled notes). Quantizing the 262k-vocabulary output layer to
4 bits broke faithfulness (73%), so it was kept at 8 bits. Asymmetric 4-bit was worse (68%).

**Making the note faster.** Profiling showed the 8-bit 262k-vocabulary output layer took 89% of each
token's time: ONNX Runtime has no fast 8-bit kernel there, so it re-expanded 168M weights per token. The
notes only ever use a few hundred tokens, so the shipped export keeps just the 453 tokens found in the
SFT training notes and prompts, at fp32, with every other token set to -1e9 (`restrict_lm_head` in
`llm/export_browser.py`). As a coverage check, the final model generates only 132 distinct tokens over
2,400 development prompts, 4 of them outside the kept set (`llm/note_vocab.py`; never the held-out
set). The download halved (357 to 172 MB). Faithfulness on the held-out 400 first went from 96.5% to
93.8% (11 more notes fall back to the template); the CIs overlap.
The vocabulary cut is not the cause: a control with the same 4-bit body and a full 262k-vocabulary fp32
output layer writes word-for-word the same note on all 25 failing cases, so it also scores 375/400
(`llm/results/vocab_ablation.json`). The difference from 96.5% comes from replacing the 8-bit output
layer with fp32, which flips a few near-tie greedy choices in the 4-bit model. Failures: a flagged
finding left out (13, mostly pleural effusion), a region the classifier did not report (9), an
unflagged finding called present (3).

**Training through the 4-bit rounding.** At full precision the note model passes 100% of these cases, so
every failure is caused by compression, and GRPO at full precision would see rewards that are almost all
1. Instead, `llm/qat.py` trains LoRA adapters through an exact simulation of the export's 4-bit rounding
(`llm/q4sim.py`; it reproduces 99.998% of ONNX Runtime's quantized weights, including its tie-breaking
and round-half-up, and agrees with ORT on 391/400 per-case verdicts). Straight-through gradients reach
the adapters, which are merged before export, so the browser runs exactly the weights that were trained.
Targets are the full-precision model's own verified notes (self-distillation) on 1,200 new real
classifier outputs from dev images in neither earlier set, plus 2,000 synthetic prompts. A further 300
new dev cases chose the checkpoint (simulated 4-bit: 94.7% to 96.7%); the held-out 400 were scored once
afterwards: 375 to 381 passing (93.8% to 95.3%). The remaining gap to the 8-bit export (96.5%) is within
noise, and the download stays half the size.

**In the browser.** The shipped files run in transformers.js 4.3.2. Two fixes
were needed and are in `llm/export_browser.py`: the WASM build has no kernel for the 4-bit embedding
lookup (`GatherBlockQuantized`), so it is rewritten with standard ONNX ops (identical outputs), and the
chat template is embedded in `tokenizer_config.json`. The app uses WebGPU when the browser offers it,
otherwise 4-thread WASM. Threads need cross-origin isolation, which GitHub Pages can't turn on with
headers, so the service worker adds COOP/COEP to every response (the page reloads once on first visit).
Seconds per note for the 3 smoke-test cases in headless Edge, desktop machine shared with other jobs:

| Backend | Notes 1 / 2 / 3 |
|---|---|
| Previous model, 1-thread WASM | 30 / 45 / 68 |
| Shipped model, 4-thread WASM | 18 / 37 / 48 |
| Shipped model, WebGPU | **17 / 19 / 32** |

A phone will be slower, which is why the
template note is shown immediately and the AI note replaces it only if, and when, it passes the
verifier. In that smoke test, 2 of 3 notes passed. The third named a region the classifier never
reported, the verifier rejected it, and the template stayed.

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
- The final numbers are on CheXpert valid (200 studies), first scored after all development (one identical re-run, see above). There is no
  external test set, and the CIs are wide.
- The cardiomegaly flag is weak (48% sensitivity at its threshold on valid).
- The LLM faithfulness sets were built from the classifier's earlier (loop-budget) checkpoint. The
  note model only sees structured output, so this measures the same task, but the score distribution
  of the final classifier differs slightly.
- Heatmaps are coarse (7×7 Grad-CAM) and not validated against radiologist segmentations; that would
  need CheXlocalize.
- Phone photos of films (CheXphoto) are not evaluated yet. The input gate lets the three photos of films
  we tried through (they are chest X-rays), so it does not protect against photo artifacts.
- The input gate can't detect a mirrored film (it looks like a normal film with the heart on the right),
  and it wrongly rejects about 0.3% of real frontal films, telling the user to get a radiologist read.
- Heatmaps can land on burned-in text markers (the review saw one on an "LT" marker on a lateral film,
  which the gate now rejects). Treat the heatmap as a pointer, not evidence.
- The LLM note adds no diagnostic information. It only rephrases the classifier output, and the
  verifier checks consistency, not clinical correctness.
- The note model is a ~170 MB one-time download and takes about 15–60 s per note on a desktop
  (WebGPU or 4-thread WASM; 17–58 s in an external reviewer's run on a loaded machine), likely longer on a phone. That is why it is opt-in and never blocks the result.

## Reproduce
```bash
pip install -r requirements.txt
# Download CheXpert-v1.0-small (Stanford AIMI) into data/chexpert/
python eval/split.py                          # patient-level split + eval/MANIFEST.json
python src/train.py --full                    # final model
python export/export_onnx.py && python export/calibrate.py --split dev   # thresholds come from dev only
python export/final_valid.py                  # one-time valid evaluation of those thresholds (human-run)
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
