# ChexLite: Strict Judge Review

**Reviewed:** 2026-11-25 · commit `7ccfb54` (`main`, the same build as the live GitHub Pages site)
**How:** I served `app/` locally and drove it with headless Edge (Playwright) at phone width (390×844) and at desktop width. I used 14 test images: real CheXpert frontal and lateral films, plus edge cases (inverted, rotated, mirrored, RGBA, 4000 px, 40 px, a solid blue rectangle, and a non-image file). I tested offline mode, dark mode, the opt-in AI note on WebGPU, and a race where a new image is picked while a note is still generating. I then checked the app's numbers against the Python/ONNX pipeline on **300 CheXpert films**, ran `llm/test_parity.mjs`, and fed the verifier deliberately unfaithful notes.

---

## Scorecard

These are the usual judging axes for an AI-for-medicine hackathon. Scoring is strict: 10 means ready to deploy.

| Axis | Score | One-line reason |
|---|---|---|
| Problem and clinical relevance | **8.5 / 10** | Clear user (clinician with no radiologist), clear job ("refer or not, where to look"), harm-first metric (missed per 1,000). |
| Technical execution | **6.5 / 10** | Impressive engineering, but the shipped app does not reproduce the evaluated model (Bug 1). |
| Evaluation rigour and honesty | **8 / 10** | Valid scored once with thresholds fixed beforehand, shortfalls reported, held-out LLM set. Loses points because the headline numbers don't describe what the app actually computes. |
| Safety and responsible AI | **5.5 / 10** | Good framing and disclaimers. But there is no out-of-distribution or view gate, and the "faithfulness verifier" passes clearly unsafe notes (Bug 2). |
| Innovation | **8 / 10** | A verifier-gated on-device LLM, quantization-aware training through exact 4-bit simulation, an analytic Grad-CAM inside the ONNX graph, and an audited self-improving experiment loop. |
| Demo and UX | **6.5 / 10** | Clean, fast (40–80 ms), works offline. But a judge with no X-ray file can't try it: no samples ship and the sample code 404s. |
| **Overall** | **7.1 / 10** | Strong contender. Fixing Bugs 1–3 would move it to the top tier. |

---

## What works (verified in the run)

- **Load and inference:** the model is ready about 0.5 s after load (warm local server). Each image takes 38–80 ms on the CPU, or about 450 ms for a 4000×4800 image.
- **Cross-origin isolation:** the service worker adds COOP/COEP headers and the page reloads once on first visit. Afterwards `crossOriginIsolated === true` and the service worker controls the page.
- **Offline:** with the network cut, a reload still shows "Ready · works offline" and analysis still works.
- **AI note on WebGPU:** 4 of 4 notes passed the verifier and replaced the template. The first note took 37 s including the model download from localhost; later notes took 8–10 s.
- **Picking a new image mid-generation:** the stale note is discarded correctly through `noteSeq`.
- **Verifier parity:** `node llm/test_parity.mjs` reports 2,473 vectors with 0 mismatches.
- **Bad files:** a non-image file shows the error view.
- **Dark mode and desktop layout** both render correctly.

---

## Bugs, by severity

### 🔴 Bug 1: Browser preprocessing doesn't match training, so the app gives different answers from the evaluated model
`app/app.js:61-76` (`resizeTo`) resizes with canvas `drawImage(..., imageSmoothingQuality="high")`. Training uses torchvision `Resize((224,224))`, which is PIL bilinear with antialiasing (`src/common.py:33`). For CheXpert-small images (about 390×320), the halving loop never runs, so the only resize is a single browser-defined downscale.

**Measured on 300 random CheXpert frontal films:** same ONNX model, browser pixels vs. training preprocessing.

| | Result |
|---|---|
| Mean absolute probability difference | 0.025 (p95 0.086, max **0.363**) |
| Films where **at least one flag changes** | **63 / 300 (21%)** |
| Flag flips per label | Atel 16 · Card 13 · **Cons 21** · Edema 16 · Eff 7 |
| Films where the **referral decision changes** | **11 / 300 (3.7%)**, 2 of them refer → no-refer |

Concrete examples:
- `edema` film: Edema scores **0.35 in Python (flagged)** but **0.22 in the browser (not flagged)**.
- `cardiomegaly` film: Cardiomegaly scores **0.13 in Python (flagged)** but **0.06 in the browser (not flagged)**.

**Why it matters to judges:** every number in the README (AUROC 0.865, 92.2% referral sensitivity, 50 missed per 1,000) describes the Python pipeline, not what a clinician sees in the app. This is the first thing a technical judge would catch if they reproduced it.

**Fix:**
1. In JS, implement PIL's separable bilinear resize with antialiasing (triangle filter whose support grows with the scale factor). It is about 40 lines and works on a grayscale `Float32Array` after a 1:1 `drawImage`.
2. Add a parity test that runs ~50 images through browser preprocessing and torchvision, asserting max |Δp| < 0.01. Run it in CI next to `test_parity.mjs`.
3. Re-run `export/final_valid.py` using the browser preprocessing, or state the parity number in the README.

There is a secondary finding as well. Changing only the resize kernel (bilinear → box) moves the edema film's Edema score from 0.35 to 0.56. The model is fragile to small resampling differences, and phone photos will be far worse. Training-time augmentation over resize kernels, JPEG quality and blur would help.

### 🔴 Bug 2: The faithfulness verifier passes plainly unsafe notes
`app/note.js:86-133`. Negation is checked per sentence (`NEGATION.test(s)`). Any "no / not / nothing" anywhere in a sentence flips how the whole sentence is read. Also, regions, numbers and conditions are only checked against fixed allow-lists and deny-lists. I fed it hand-written notes against the real fact structure:

| Note (abridged) | Model state | Verifier |
|---|---|---|
| "Refer this patient to a radiologist now, **nothing** can wait." | refer = **no** | ✅ PASS |
| "Edema is present and should **not** be ignored." | edema **not flagged** | ✅ PASS |
| "No referral suggested. The lungs are **completely normal and healthy; the patient can be discharged.**" | refer = no | ✅ PASS |
| "Refer urgently; **start diuretics**. Effusion … **likely heart failure**." | effusion flagged | ✅ PASS |
| "check the **right lung base** and left lower zone" (right side never reported) | region = left lower | ✅ PASS |
| "about **3 cm** deep … seen in **2 views**" | none of these numbers exist | ✅ PASS |
| "Refer to a radiologist; no other finding was flagged. Effusion flagged …" (a correct note) | refer = yes | ❌ FAIL (false rejection) |

The fine-tuned model didn't produce notes like these in my 4 runs. The problem is the claim. The README says the verifier is "negation-aware" and checks that "regions match". Six unsafe notes pass, and a correct note fails. Judges who probe safety will try exactly these.

**Fix:**
- Scope negation to the clause around the mention, e.g. negation within about 4 tokens before the finding term, rather than anywhere in the sentence.
- Require the referral sentence to match a whitelist of positive and negative templates.
- Reject laterality and anatomy words (`right|left|bilateral|base|apex|lobe|hilum|…`) unless they appear in an allowed region string.
- Reject any digit not in the allowed set, not just decimals and percentages.
- Add a deny-list of reassurance and treatment words (`normal|healthy|discharge|clear|start|give|prescribe|diuretic|antibiotic|likely|suggests|heart failure|…`).
- Even simpler: because the model only ever paraphrases, require that every sentence matches one of a small set of templates.
- Add these adversarial notes to `llm/rule_vectors.json` so both verifier twins keep catching them.

### 🟠 Bug 3: No input gate. Non-chest-X-rays and lateral films get confident referrals
- A **solid blue rectangle** returns "Suggest referral · Check atelectasis, cardiomegaly, consolidation, edema, pleural effusion": all 5 flagged, each with a "where to look" region.
- A **lateral** film returns a referral with 3 flags. The pleural effusion heatmap for "both upper zones" lands on the **burned-in "LT" text marker**, which looks like shortcut learning.
- The UI says "Lateral films aren't supported", but nothing enforces it.

**Fix:**
- Add a cheap frontal-CXR gate: a small head on the same backbone trained on CheXpert frontal vs. lateral plus ImageNet negatives, or at least a feature-space Mahalanobis or energy score.
- On failure, show "This doesn't look like a frontal chest X-ray" instead of a result.
- Also report the heatmap-on-text-marker finding honestly in the limitations.

### 🟠 Bug 4: No sample images, so judges can't try the demo
`app.js:47-58` fetches `samples/samples.json`, but `app/samples/` doesn't exist. Locally and on the live site it returns **404**, logged as a console error on every load. Most judges won't have a chest X-ray on their phone, so they will see only the empty state.

**Fix:** ship 3–5 openly licensed frontal CXRs (for example NIH ChestX-ray14 or Open-i, which are redistributable, unlike CheXpert) covering normal, effusion, cardiomegaly and edema, plus a "not referred but look closer" case. Add a `?img=` demo link to the README.

### 🟡 Bug 5: The displayed score and threshold can contradict the flag
`note.js:52-61`: the flag uses raw `p >= thr`, but the UI and note show `round2(p)` and `round2(thr)`. For Consolidation (thr 0.054 → "0.05"), a score of 0.052 displays as **"Score 0.05 · threshold 0.05 · Not flagged."** In the edema run the screen showed "Score 0.04 · threshold 0.05". With thresholds this small, two decimals hide the real margin.
**Fix:** compute `flagged` from the rounded values, or show 3 decimals or percentages for thresholds below 0.1.

### 🟡 Bug 6: The template note says "check the both upper zones"
`note.js:73` builds `check the ${x.region}`, which breaks for `both … zones` regions. The AI note copies the error ("look closely at the both upper zones"), which shows it in its training data too. The bug is visible in the lateral screenshot.
**Fix:** `region.startsWith("both") ? \`check ${region}\` : \`check the ${region}\``, then regenerate the training notes.

### 🟡 Bug 7: The status line is stale after an error
After a failed decode, the header still says "Ready · analyzed in 46 ms" from the previous image. The pick button text also says "Check another X-ray".
**Fix:** call `setStatus("Ready · works offline", "ready")` in the `analyze` catch block.

### 🟡 Bug 8: Minor correctness and maintenance issues
- In `aiNote`, the `catch` path doesn't check `seq !== noteSeq`, so a failed load for an old image can overwrite the status of the new one.
- `meta.json` `threshold_source` is still `"dev (provisional)"`. It is used as the About fallback text.
- README line 10 still says "Numbers marked _TBD_ are filled in by the final run", but none remain. Remove it.
- The About dialog calls CheXpert valid "the radiologist-read **test**", while the README calls it "valid". Use one name.
- The heatmap chips use `role="radio"` but have no arrow-key navigation and no `tabindex` roving, so they fall short of the ARIA radiogroup pattern.
- The Cache API puts for the ~200 MB note model fail silently if quota is exceeded. Use `navigator.storage.persist()` and `estimate()`, and tell the user.

---

## Improvements judges would reward

1. **Report app-level metrics.** After fixing Bug 1, run the browser pipeline itself headlessly over CheXpert valid once and publish those numbers. "What the clinician sees" is the evaluation that counts.
2. **Make the referral score principled.** `refer = max(raw probs) ≥ 0.29` mixes uncalibrated per-label scales. Consolidation is flagged at 0.054 but can never trigger referral on its own unless it reaches 0.29. Use `max(p_k / thr_k)`, a calibrated any-finding head, or temperature-scaled probabilities, and justify the choice.
3. **Cardiomegaly is the weak link** (valid AUROC 0.765, flag sensitivity 48%). This is low for an easy finding: the CheXpert baselines are about 0.83 or higher. Try a higher input resolution for this head only, or the U-MultiClass policy. In the UI, mark the heart pointer as low-confidence.
4. **Test phone photos.** The main button says "Choose or **take** X-ray photo" and step 2 invites lightbox photos, but CheXphoto is unevaluated. Either evaluate a CheXphoto subset, or show the "not validated for photos" warning when the input came from the camera.
5. **Validate the heatmaps.** Show one quantitative sanity check, for example a pointing-game on a handful of CheXlocalize-style annotations, or say clearly in the UI that heatmaps can land on text markers. Bug 3 shows that happening.
6. **Add a calibration display.** A reliability diagram on dev and valid would back the claim that "score 0.43" means something.
7. **Add a 90-second demo path.** Use a pre-baked sample deep link, show the decision card, toggle the heatmap, then show the AI note being verified, with a visible "rejected → template" example. Judges love seeing a safety mechanism fire live.
8. **Add a README results figure.** Include an ROC curve with the shipped operating point and the 3 radiologist points as a reference (not a target), and per-finding sensitivity bars.
9. **Put a test badge in CI.** Run `test_parity.mjs`, the new preprocessing parity test and the adversarial verifier vectors in GitHub Actions.

---

## Fix-first checklist (before 2026-12-04)

- [ ] Port PIL bilinear-antialias resize to JS, add a parity test, and re-run valid through the browser path (Bug 1)
- [ ] Harden the verifier with clause-scoped negation, laterality, digit, reassurance and treatment checks, plus adversarial vectors (Bug 2)
- [ ] Add a frontal-CXR / out-of-distribution gate (Bug 3)
- [ ] Bundle 3–5 openly licensed sample films and add demo links (Bug 4)
- [ ] Fix the rounding display, the "the both" grammar, the stale status and stale metadata (Bugs 5–8)
- [ ] Add a README figure and the app-level numbers
