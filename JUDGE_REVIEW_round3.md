# CheXLite: Harsh Judge's Review

Repository: https://github.com/andrewlee23023-maker/CheXLite
Reviewed: 2026-11-29, against the AI for Medicine Global Student Hackathon challenge and rubric.
Method: the repository was read through the GitHub API (README, eval, export, experiment and LLM
scripts, results JSON, commit history). The training and eval code was not run, so the
reproduction problems below come from reading the scripts, not from a failed run.

**Verdict:** This is a top-decile entry on rigor, and it is in contention for the Research &
Reproducibility track. As it stands, though, it would be marked down hard in four places. One of them
could get it flagged under the rules. The project also spends most of its effort on the part that
matters least.

---

## Things that would cost points or get the entry flagged

### 1. There is no AI-assistance disclosure, and the rules require one
- 25 of the 34 commits are co-authored by Claude, and the repo includes `CLAUDE.md` and `.claude/agents/`.
- The README never says that Claude Code wrote the code, the README or the experiments. It only
  mentions Claude-written training notes and the "Opus orchestrator".
- The challenge says to add a disclosure line naming the tools and what they did. A judge who opens
  `.claude/` and finds no disclosure will assume the entry was hiding it.
- The README also cites an "external review" and a "round-2 judge review" several times without saying
  who did them. If they were AI reviewers, say so.

### 2. The README claims CI that does not exist
- It says the verifier twins are "checked in CI".
- There is no `.github/workflows/` folder. The only Actions runs are GitHub Pages deploys.
- That claim is false, and false claims hit hardest in a contest that scores honesty.

### 3. The reproduction steps do not work for anyone but the author
- `export/final_valid.py` and `export/calibrate.py` both hard-code `MAIN = REPO.parent / "chexlite"`.
  That is a sibling checkout on the author's machine that holds the data, splits and venv. A stranger
  who clones the repo gets a crash.
- The valid-run audit log (`experiments/valid_runs.log`) is described as "not tracked". So the
  "scored once, re-run once" claim cannot be checked.
- `requirements.txt` has 8 unpinned packages. It leaves out `transformers`, `peft`, `onnx`,
  `onnxruntime` and `anthropic`, which the scripts import. It also leaves out whatever `.venv-export`
  needs.
- There is no lighter path that reproduces the valid numbers from the released ONNX file without
  retraining.

### 4. There is no video link in the README
- A video "a stranger can follow without installing anything" is an explicit marker of a good entry.
  If it exists, link it at the top.

---

## Weaknesses in the science

### The headline clinical numbers hide the worst one
- From `experiments_results/final_valid.json`: 57 studies were "No referral suggested", and 10 of them
  had a finding.
- That is an NPV of 82%: about 1 in 6 "all clear" films was positive. This is the number a clinician
  lives with, and it is not in the README.
- "50 missed per 1,000" only holds at valid's 64% prevalence. That is an enriched academic set, not a
  rural clinic. Report NPV and the miss rate across a range of realistic prevalences.

### There is no baseline comparison where it counts
- The only "baseline" is the project's own ablation on dev.
- On valid, compare against at least:
  - **Refer everyone:** 100% sensitivity, 100% referred. The real value claim is "we cut referrals by
    28.5% at the cost of 10 misses", so put it in those terms.
  - **Published CheXpert results on the same 200 studies.** The CheXpert paper's models were roughly
    0.89–0.90 mean AUROC on these five labels (check the exact figures). This entry's 0.865, and
    cardiomegaly at 0.765, are clearly behind. Say so.
- One sentence says the radiologists' operating points are a "reference point" and then gives no
  numbers. Either plot the ROC curves with the radiologist points on them, or delete the sentence.

### There is no independent test set
- CheXlocalize test was planned as the held-out set and was never obtained.
- In an earlier version, `calibrate.py`'s docstring said final thresholds would come from valid. That
  changed in the last commit. It was fixed correctly before scoring, but it means valid is both the only
  held-out set and something the protocol once planned to tune on.
- With 200 studies, the sensitivity CI is 86–96%. State plainly that this is one small, heavily reused
  public set.

### The "self-improving experiment loop" is mostly infrastructure
- It ran 8 experiments and kept one change, which `experiments/NOTES.md` itself calls within noise.
- The README rejects EfficientNet because its CI overlaps, but the change that was kept has an
  overlapping CI too.
- Retraining at full budget added +0.018 AUROC, six times more than everything the loop found. That
  shows compute beat ideas, the opposite of the loop's premise.
- Pitch it as eval hygiene (frozen eval, tamper check, ratchet), not as a source of gains.

### The input gate evaluation is anecdotal
- The out-of-distribution claims rest on 4 outside films and 11 random images.
- The thresholds were tuned on those 4 films, which the README admits.
- The three phone photos of films pass straight through, yet phone photos are the realistic input for
  the target user.

### The "phone-sized" claim is never measured on a phone
- The README has no latency number for the image model at all.
- All note-model timings come from a desktop.
- The core deployment claim is unevaluated.

---

## Scope: the language model is a detour

- Roughly half of the 4,000-word README covers the Gemma note model: SFT, GRPO, QAT, the 4-bit
  simulator, vocabulary pruning and three verifier versions.
- By the README's own account it adds no diagnostic information, costs a 170 MB download and takes
  17–60 s per note. When it fails, it falls back to the template that was always on screen.
- The allow-list verifier was built from the model's own dev sentences, so a 95% pass rate partly
  measures the model matching its own style. Correct notes written by Claude pass 0 of 400 times.
- The challenge says to define the evaluation before spending the event on an interface. A judge will
  read this as impressive engineering aimed at a non-problem, while the actual clinical gaps stay open
  (cardiomegaly flag at 48% sensitivity, effusion heatmap pointing to the wrong place, no phone-photo
  test).

---

## Problem and venture

- There is no clinician input, no user interviews and no evidence of demand.
- The described user is "a GP, clinical officer or nurse" with no named setting, country or workflow.
- The model was trained on Stanford patients and is pitched at low-resource clinics, where TB matters
  most. The limitations section admits the tool says nothing about TB.
- This will not place in Most Promising Venture.

---

## What is genuinely strong

- **Thresholds were frozen on dev before valid was scored, and the shortfall is reported** (92.2%
  against a 95% target) instead of retuned. Most entries will not do this.
- **The browser preprocessing is byte-for-byte identical to the Python pipeline.** The 21% flag-flip
  bug was found and shown before and after on 300 films. That is rare rigor.
- **Failure cases are shown in the product itself:** the effusion heatmap caption and the cardiomegaly
  48% sensitivity.
- **The limitations section is real, not decoration.**
- The live demo is up, and the sample links work.

---

## Estimated scores (harsh)

The four judging criteria were not spelled out in the challenge text, so these are a best guess.

| Criterion | Score | Why |
|---|---|---|
| Technical Depth | 8/10 | Deep, but much of the depth went into the note model, which adds no diagnostic value |
| Rigor & Reproducibility | 6.5/10 | Strong protocol, undercut by the false CI claim, the hard-coded `../chexlite` paths, missing dependencies, an untracked audit log and no external baseline |
| Impact / Problem | 5.5/10 | Real problem, but no users, an untested phone claim, and population shift away from the target setting |
| Presentation | 5/10 | A 4,000-word README buries the result; no video link; no ROC plot |

---

## Fixes before Dec 4, in priority order

1. Add an AI-disclosure section to the README: Claude Code wrote the code and README, ran the
   experiment loop, and did the reviews.
2. Remove the CI claim, or add a 10-line GitHub Actions workflow that runs `tests/test_resize.mjs` and
   `llm/test_parity.mjs`.
3. Replace the `REPO.parent / "chexlite"` paths with a configurable data root, complete and pin
   `requirements.txt`, and commit `valid_runs.log`.
4. Add NPV, a refer-everyone baseline, the published CheXpert comparison and an ROC plot with the
   radiologist points.
5. Put a 250-word summary and the video link at the top. Move the note-model material into
   `docs/llm.md`.
6. Time the image model on one real phone and report it.
