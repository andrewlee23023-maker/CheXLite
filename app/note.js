// Clinician note: facts from model outputs, a templated note, and a deterministic allow-list faithfulness
// verifier. The LLM note is shown only if verify() passes; otherwise the template is shown.
// llm/note_rules.py is the Python twin of this file, and llm/rule_vectors.json keeps them in sync.

export const DISPLAY = {
  "Atelectasis": "Atelectasis",
  "Cardiomegaly": "Cardiomegaly",
  "Consolidation": "Consolidation",
  "Edema": "Edema",
  "Pleural Effusion": "Pleural effusion",
};

export const REGIONS = [];
for (const lvl of ["upper", "middle", "lower"]) {
  REGIONS.push(`both ${lvl} zones`);  // listed first: "both lower zones" must not match "lower zone" rules
  for (const side of ["right", "left"]) REGIONS.push(`${side} ${lvl} zone`);
  REGIONS.push(`central ${lvl} chest`);
}

// Strongest part of a [h*w] cam (values 0..1) -> named zone. Vertical level from the weighted
// centroid; side from how the activation mass splits across image thirds, so bilateral activation
// reads as "both" rather than averaging to "central". Assumes a standard frontal film, with the
// patient's right on the image's left.
export function camRegion(cam, h, w) {
  let sy = 0, s = 0, mr = 0, mc = 0, ml = 0;
  for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) {
    const v = cam[i * w + j];
    if (v < 0.5) continue;
    const x = (j + 0.5) / w;
    sy += v * (i + 0.5) / h; s += v;
    if (x < 1 / 3) mr += v; else if (x > 2 / 3) ml += v; else mc += v;
  }
  if (s === 0) return null;
  const y = sy / s;
  const lvl = y < 1 / 3 ? "upper" : y < 2 / 3 ? "middle" : "lower";
  if (mr >= 0.3 * s && ml >= 0.3 * s) return `both ${lvl} zones`;
  if (mc >= mr && mc >= ml) return `central ${lvl} chest`;
  return mr > ml ? `right ${lvl} zone` : `left ${lvl} zone`;
}

export function buildFacts(probs, cams, meta) {
  const [h, w] = meta.cam_size;
  const findings = meta.labels.map((label, k) => {
    const p = probs[k], thr = meta.flag_thresholds[label];
    return { label, name: DISPLAY[label], p: round2(p), thr: round2(thr), p_raw: p, thr_raw: thr, flagged: p >= thr,
             region: camRegion(cams.subarray(k * h * w, (k + 1) * h * w), h, w) };
  });
  const any = Math.max(...probs);
  return { refer: any >= meta.refer_threshold, any_score: round2(any), refer_threshold: round2(meta.refer_threshold), findings };
}

const round2 = (x) => Math.round(x * 100) / 100;

// "the right lower zone", but "both lower zones" (no article).
export const regionPhrase = (r) => (r.startsWith("both") ? r : `the ${r}`);

export function templateNote(f) {
  const flagged = f.findings.filter((x) => x.flagged);
  const clear = f.findings.filter((x) => !x.flagged);
  const out = [];
  if (f.refer) out.push("Refer to a radiologist: the screening score is above the referral threshold.");
  else if (flagged.length) out.push("No referral suggested: the overall score is below the referral threshold, but some areas are worth a closer look.");
  else out.push("No referral suggested: no finding passed the screening threshold. This does not rule out disease.");
  for (const x of flagged) {
    out.push(`${x.name} flagged (score ${x.p.toFixed(2)})${x.region ? `: check ${regionPhrase(x.region)}` : ""}.`);
  }
  if (f.refer && flagged.length === 0) {
    out.push("No single finding passed its own threshold, but the combined score did, so a radiologist read is still advised.");
  }
  if (clear.length) out.push(`Not flagged: ${clear.map((x) => x.name.toLowerCase()).join(", ")}.`);
  out.push("This screens for five findings only. It is not a diagnosis and does not replace clinical judgment.");
  return out.join(" ");
}

const sentences = (t) => t.split(/(?<=[.!?])\s+|\n+/).map((s) => s.trim()).filter(Boolean);

// Verifier v3: an ALLOW-LIST (twin of verify() in llm/note_rules.py). Every sentence must match one of
// these patterns in full, or the note is rejected; the slots are then checked against the facts.
// {F} = one finding name, {FL} = a list of names, {N} = a number, {R} = a region (optionally after "the").
// Slot names are listed in order of appearance. Built from the sentences the note models write on dev
// cases plus the template's own sentences. A phrasing outside this list cannot pass, however it is worded.
export const SENTENCE_PATTERNS = [
  // referral = yes
  ["refer_yes", String.raw`Refer to a radiologist: the screening score is above the referral threshold\.`, []],
  ["refer_yes", String.raw`Refer to a radiologist\.`, []],
  ["refer_yes", String.raw`Referral to a radiologist is recommended \(overall score {N} vs threshold {N}\)\.`, ["any", "rthr"]],
  ["refer_combined", String.raw`None of the five findings crossed its own threshold, yet the combined score is high enough that a specialist read is advised\.`, []],
  ["refer_combined", String.raw`No single finding passed its own threshold, but the combined score did, so a radiologist read is still advised\.`, []],
  // referral = no
  ["refer_no_some", String.raw`No referral suggested: the overall score is below the referral threshold, but some areas are worth a closer look\.`, []],
  ["refer_no_none", String.raw`No referral suggested: no finding passed the screening threshold\.`, []],
  ["refer_no", String.raw`No referral suggested\.`, []],
  ["refer_no", String.raw`Referral is not suggested\.`, []],
  ["refer_no", String.raw`Referral is not suggested: the overall score {N} is below the threshold of {N}\.`, ["any", "rthr"]],
  ["refer_no_some", String.raw`Referral is not suggested by the overall score \({N} vs {N}\), but review the highlighted areas\.`, ["any", "rthr"]],
  ["refer_no", String.raw`Referral to a radiologist is not suggested for this film\.`, []],
  // one flagged finding
  ["flag", String.raw`{F} flagged \(score {N}\)(?:: check {R})?\.`, ["f", "p", "r"]],
  ["flag", String.raw`{F} is flagged with a score of {N}(?:; look closely at {R})?\.`, ["f", "p", "r"]],
  ["flag", String.raw`(?:Possible )?{F} was flagged(?:(?:;|, so) (?:please )?check {R})?\.`, ["f", "r"]],
  ["flag", String.raw`The model flags {F} in {R} \(score {N}\)\.`, ["f", "r", "p"]],
  // findings not flagged
  ["clear", String.raw`Not flagged: {FL}\.`, ["fl"]],
  ["clear", String.raw`No flag for {FL}\.`, ["fl"]],
  ["clear", String.raw`The model did not flag {FL}\.`, ["fl"]],
  ["clear", String.raw`{FL} (?:were|was) not flagged\.`, ["fl"]],
  // disclaimers
  ["info", String.raw`This screens for five findings only\.`, []],
  ["info", String.raw`It is not a diagnosis and does not replace clinical judgment\.`, []],
  ["info", String.raw`This tool only screens for five findings and is not a diagnosis; use clinical judgment\.`, []],
  ["info", String.raw`Screening aid only, limited to five findings: it does not replace clinical judgment\.`, []],
  ["info", String.raw`This is a screening aid only\.`, []],
  ["info", String.raw`This is a screening aid, not a diagnosis\.`, []],
  ["info", String.raw`This does not rule out disease\.`, []],
];
const NAME_TO_LABEL = Object.fromEntries(Object.entries(DISPLAY).map(([label, name]) => [name.toLowerCase(), label]));
const F = `(?:${Object.keys(NAME_TO_LABEL).join("|")})`;
const SLOT = [["{FL}", `(${F}(?:(?:,? (?:and|or) |, )${F})*)`], ["{F}", `(${F})`], ["{N}", String.raw`(\d+(?:\.\d+)?|\.\d+)`],
  ["{R}", `(?:the )?(${REGIONS.join("|")})`]];
const COMPILED = SENTENCE_PATTERNS.map(([kind, pat, slots]) => {
  let src = pat;
  for (const [k, v] of SLOT) src = src.split(k).join(v);
  return [kind, new RegExp(`^${src}$`, "i"), slots];
});
const F_RE = new RegExp(F, "gi");
const TOL = 0.006;   // notes copy the 2-decimal values shown in the prompt

export function verify(note, f) {
  const problems = [];
  const ss = sentences(note);
  const words = note.trim().split(/\s+/).length;
  if (words > 120) problems.push(`too long (${words} words)`);
  const byLabel = Object.fromEntries(f.findings.map((x) => [x.label, x]));
  const nFlagged = f.findings.filter((x) => x.flagged).length;
  let yes = 0, no = 0;
  const stated = new Set();
  for (const s of ss) {
    let hit = null;
    for (const [kind, rx, slots] of COMPILED) {
      const m = s.match(rx);
      if (m) { hit = [kind, Object.fromEntries(slots.map((k, i) => [k, m[i + 1] ?? null]))]; break; }
    }
    if (!hit) { problems.push(`sentence outside the allowed note grammar: "${s}"`); continue; }
    const [kind, g] = hit;
    if (g.any != null && Math.abs(parseFloat(g.any) - f.any_score) > TOL) problems.push(`overall score ${g.any} not from model`);
    if (g.rthr != null && Math.abs(parseFloat(g.rthr) - f.refer_threshold) > TOL) problems.push(`referral threshold ${g.rthr} not from model`);
    if (kind === "refer_yes" || kind === "refer_combined") {
      yes++;
      if (kind === "refer_combined" && nFlagged) problems.push("says no finding passed its threshold, but one did");
    } else if (kind.startsWith("refer_no")) {
      no++;
      if (kind === "refer_no_some" && !nFlagged) problems.push("points to flagged areas, but nothing was flagged");
      if (kind === "refer_no_none" && nFlagged) problems.push("says no finding passed its threshold, but one did");
    } else if (kind === "flag") {
      const x = byLabel[NAME_TO_LABEL[g.f.toLowerCase()]];
      if (!x.flagged) { problems.push(`unflagged ${x.label} reported as flagged`); continue; }
      stated.add(x.label);
      if (g.p != null && Math.abs(parseFloat(g.p) - x.p) > TOL) problems.push(`${x.label} score ${g.p} not from model`);
      if (g.r != null && (x.region || "").toLowerCase() !== g.r.toLowerCase()) problems.push(`region "${g.r.toLowerCase()}" not reported for ${x.label}`);
    } else if (kind === "clear") {
      for (const name of g.fl.match(F_RE) || []) {
        const l = NAME_TO_LABEL[name.toLowerCase()];
        if (byLabel[l].flagged) problems.push(`flagged ${l} listed as not flagged`);
      }
    }
  }
  if (f.refer && !yes) problems.push("missing referral recommendation");
  if (f.refer && no) problems.push("declines referral but model recommends it");
  if (!f.refer && yes) problems.push("recommends referral but model did not");
  if (!f.refer && !no) problems.push("missing no-referral statement");
  for (const x of f.findings) if (x.flagged && !stated.has(x.label)) problems.push(`flagged ${x.label} not reported`);
  return { ok: problems.length === 0, problems };
}

// Grammar-only touch-ups, applied AFTER a note passes verify(): "check the both lower zones" ->
// "check both lower zones"; "Not flagged: atelectasis or pleural effusion" -> "Not flagged: atelectasis,
// pleural effusion" (the template's list style).
export function polishNote(text) {
  return text
    .replace(/\bthe (both \w+ zones)\b/gi, "$1")
    .replace(/\b(Not flagged: [^.]*?),? or /g, "$1, ");
}
