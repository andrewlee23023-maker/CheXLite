# ChexLite note model: details

Detailed write-up of the note model; the summary and caveats are in the [README](../README.md#note-model-optional). Code paths are relative to the repository root.

## Training and export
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
  note model was trained on, at full precision (see below). Each file is under 90 MB so GitHub Pages can serve it; the weights total ~172 MB, and with the tokenizer and runtime the download is ~235 MB.
  It runs in transformers.js on WebGPU when available, otherwise multithreaded WASM.

**Faithfulness verifier, version 3: an allow-list** (`../app/note.js`, twin in `../llm/note_rules.py`; the two
agree on all 4,714 test vectors in `../llm/rule_vectors.json`, checked by `node llm/test_parity.mjs`, run locally). The notes are formulaic, so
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
in its output layer (`restrict_lm_head` in `../llm/export_browser.py`; every other token is set to -1e9). Of 16
unsafe notes an AI reviewer (Claude) wrote to get past version 2, 9 cannot be produced at all ("clearly",
"congestion", "artifact", "large", "centimetres", "worry", …). The other 7 can, and version 2 passed them;
version 3 rejects all 7 ("The model did not flag edema, which is present", "Refer to a radiologist only if
symptoms persist", "This finding is not important", …).

How the rules got here. Version 1 was a deny-list; a first AI review (Claude) got six unsafe notes past it.
Version 2 hardened the deny-list (negation scope, location and number checks, banned words); a second AI review (Claude)
got the 7 notes above past it. Every one of those notes is now a test vector with a fixed expected verdict
(`../llm/adversarial_notes.py`). Version 2 is kept as `verify_v2`, because the training scripts (SFT data
filter, GRPO reward, QAT targets) used it.

What the switch cost and caught:
- *Held-out 400, shipped model* (scored once from the saved notes, `../llm/score_shipped.py`): 381/400 under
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

## Faithfulness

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
`../llm/export_browser.py`). As a coverage check, the final model generates only 132 distinct tokens over
2,400 development prompts, 4 of them outside the kept set (`../llm/note_vocab.py`; never the held-out
set). The download halved (357 to 172 MB). Faithfulness on the held-out 400 first went from 96.5% to
93.8% (11 more notes fall back to the template); the CIs overlap.
The vocabulary cut is not the cause: a control with the same 4-bit body and a full 262k-vocabulary fp32
output layer writes word-for-word the same note on all 25 failing cases, so it also scores 375/400
(`../llm/results/vocab_ablation.json`). The difference from 96.5% comes from replacing the 8-bit output
layer with fp32, which flips a few near-tie greedy choices in the 4-bit model. Failures: a flagged
finding left out (13, mostly pleural effusion), a region the classifier did not report (9), an
unflagged finding called present (3).

**Training through the 4-bit rounding.** At full precision the note model passes 100% of these cases, so
every failure is caused by compression, and GRPO at full precision would see rewards that are almost all
1. Instead, `../llm/qat.py` trains LoRA adapters through an exact simulation of the export's 4-bit rounding
(`../llm/q4sim.py`; it reproduces 99.998% of ONNX Runtime's quantized weights, including its tie-breaking
and round-half-up, and agrees with ORT on 391/400 per-case verdicts). Straight-through gradients reach
the adapters, which are merged before export, so the browser runs exactly the weights that were trained.
Targets are the full-precision model's own verified notes (self-distillation) on 1,200 new real
classifier outputs from dev images in neither earlier set, plus 2,000 synthetic prompts. A further 300
new dev cases chose the checkpoint (simulated 4-bit: 94.7% to 96.7%); the held-out 400 were scored once
afterwards: 375 to 381 passing (93.8% to 95.3%). The remaining gap to the 8-bit export (96.5%) is within
noise, and the download stays half the size.

**In the browser.** The shipped files run in transformers.js 4.3.2. Two fixes
were needed and are in `../llm/export_browser.py`: the WASM build has no kernel for the 4-bit embedding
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

## Caveats

- The LLM faithfulness sets were built from the classifier's earlier (loop-budget) checkpoint. The
  note model only sees structured output, so this measures the same task, but the score distribution
  of the final classifier differs slightly.

- The LLM note adds no diagnostic information. It only rephrases the classifier output, and the
  verifier checks consistency, not clinical correctness.

- The note model is a ~170 MB one-time download and takes about 15–60 s per note on a desktop
  (WebGPU or 4-thread WASM; 17–58 s in a run by an AI reviewer (Claude) on a loaded machine), likely longer on a phone. That is why it is opt-in and never blocks the result.
