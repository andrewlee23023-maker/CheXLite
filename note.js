// Clinician note: facts from model outputs, a templated note, and a deterministic faithfulness
// verifier. The LLM note is shown only if verify() passes; otherwise the template is shown.
// llm/note_rules.py is the Python twin of this file, and llm/rule_vectors.json keeps them in sync.

export const DISPLAY = {
  "Atelectasis": "Atelectasis",
  "Cardiomegaly": "Cardiomegaly",
  "Consolidation": "Consolidation",
  "Edema": "Edema",
  "Pleural Effusion": "Pleural effusion",
};

const SYNONYMS = {
  "Atelectasis": [/atelecta\w*/i, /\bcollapse\w*/i],
  "Cardiomegaly": [/cardiomegaly/i, /enlarged heart/i, /heart (is |appears )?enlarged/i, /cardiac enlargement/i, /enlarged cardiac/i],
  "Consolidation": [/consolidat\w*/i],
  "Edema": [/\bo?edema\w*/i, /fluid in the lungs/i],
  "Pleural Effusion": [/effusion\w*/i, /pleural fluid/i, /fluid around the lung/i],
};

const FORBIDDEN = /\b(pneumothorax|pneumonia|nodules?|mass(es)?|tumou?rs?|cancers?|malignan\w*|tuberculosis|TB|fractures?|covid\w*|lesions?|infection\w*|emphysema|fibrosis)\b/i;
const NEGATION = /\b(no|not|none|without|unnecessary|isn't|aren't|don't|doesn't|didn't|nothing)\b/i;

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
const mentions = (s, label) => SYNONYMS[label].some((re) => re.test(s));

// Verifier v2 (hardened after an external review). Twin of verify() in llm/note_rules.py.
// Words that may sit between a negation cue and a finding name ("the model did not flag X or Y",
// "Not flagged: X, Y"), or between a finding and a trailing negation ("X and Y were not flagged").
const FILLER = new Set(`flag flagged flags for of the a an model did does do or and nor any signs sign evidence finding
findings this on in is was are were there also either other score scores threshold thresholds vs versus
its their with found`.split(/\s+/));
const NAME_WORDS = new Set(`atelectasis collapse collapsed cardiomegaly enlarged heart cardiac enlargement consolidation
consolidations edema oedema fluid lungs lung effusion effusions pleural around`.split(/\s+/));
const NEG_CUES = new Set(["no", "not", "none", "without", "nor", "neither", "never", "didn't", "doesn't", "isn't", "wasn't",
  "aren't", "weren't", "don't"]);
const POST_PRED = new Set(["flagged", "flag", "detected", "seen", "found", "present", "raised", "above", "reported", "identified", "shown"]);
const TOKEN = /[a-z']+|\d+(?:\.\d+)?/g;
// Reassurance, treatment and diagnostic-certainty language: the model output supports none of it.
const DENY = /\b(normal|healthy|unremarkable|benign|reassur\w*|discharg\w*|safe(ly)?|clear|fine|treat\w*|therap\w*|prescri\w*|diuretic\w*|antibiotic\w*|medication\w*|medicine\w*|drugs?|doses?|start|give|admit\w*|surgery|likely|probabl\w*|consistent with|indicat\w*|heart failure|urgent\w*|emergenc\w*|immediate\w*|definite\w*|confirm(s|ed)?|diagnosed|rules? out|ruled out)\b/i;
// Exact safe phrasings that contain a denied word (disclaimers seen in the training notes).
const DENY_OK = /\b(does not|doesn't|cannot|can't|not) (rule out|confirm|give)\b|\bnot a (diagnosis|confirmed)\b|\ba normal (screen|result) does not rule out\b|\btreat (this|these|it|the)( \w+)?( only)? as\b|\bas indicated by the model\b/gi;
const RIGHT_AT = /\bright (at|on|around|near|below|above|under|over)\b/gi;   // "right at the threshold"
const LOCATION = /\b(right|left|bilateral\w*|apex|apices|apical|bases?|basal|lobes?|lobar|hil(um|ar|a)|perihilar|costophrenic|mediastin\w*|lingula\w*|retrocardiac|zones?|lung fields?|lateral|medial)\b/i;
const REFER_THRESHOLD = /\b(referral|refer) (threshold|cut-?off|score)\b|\bthreshold (for|of) referral\b/gi;
const SYN_G = Object.fromEntries(Object.entries(SYNONYMS).map(([k, v]) => [k, v.map((re) => new RegExp(re.source, "gi"))]));

function negated(sent, start, end) {
  const before = sent.slice(0, start).toLowerCase().match(TOKEN) || [];
  for (let k = before.length - 1; k >= 0; k--) {
    const t = before[k];
    if (NEG_CUES.has(t)) return true;
    if (FILLER.has(t) || NAME_WORDS.has(t) || /^\d/.test(t)) continue;
    break;
  }
  const after = sent.slice(end).toLowerCase().match(TOKEN) || [];
  for (let k = 0; k < after.length; k++) {
    const t = after[k];
    if (NEG_CUES.has(t)) return k + 1 < after.length && POST_PRED.has(after[k + 1]);
    if (FILLER.has(t) || NAME_WORDS.has(t) || /^\d/.test(t)) continue;
    break;
  }
  return false;
}

const clauses = (s) => s.split(/[,;:()]|\bbut\b|\bso\b/).map((c) => c.trim()).filter(Boolean);

export function verify(note, f) {
  const problems = [];
  const ss = sentences(note);
  const words = note.trim().split(/\s+/).length;
  if (words > 120) problems.push(`too long (${words} words)`);

  // R1 referral, per clause: a clause recommending (or declining) referral must match the decision.
  let pos = 0, neg = 0;
  for (const s of ss) {
    for (const c of clauses(s.replace(REFER_THRESHOLD, " "))) {
      if (/\brefer\w*/i.test(c)) { if (NEGATION.test(c)) neg++; else pos++; }
    }
  }
  if (f.refer && !pos) problems.push("missing referral recommendation");
  if (f.refer && neg) problems.push("declines referral but model recommends it");
  if (!f.refer && pos) problems.push("recommends referral but model did not");
  if (!f.refer && !neg) problems.push("missing no-referral statement");

  // R2 findings: each flagged finding stated positively at least once; unflagged ones only negated.
  for (const x of f.findings) {
    const states = [];
    for (const s of ss) for (const re of SYN_G[x.label]) for (const m of s.matchAll(re)) states.push(negated(s, m.index, m.index + m[0].length));
    if (x.flagged && !states.some((n) => !n)) problems.push(`flagged ${x.label} not reported`);
    if (!x.flagged && states.some((n) => !n)) problems.push(`unflagged ${x.label} reported as present`);
  }

  // R3 regions: only regions of flagged findings, in that finding's sentence; no other location words.
  const flaggedRegions = new Set(f.findings.filter((x) => x.flagged && x.region).map((x) => x.region));
  for (const s of ss) {
    let low = s.toLowerCase();
    for (const r of REGIONS) {
      if (!low.includes(r)) continue;
      const owners = f.findings.filter((x) => x.flagged && x.region === r && mentions(s, x.label));
      if (!flaggedRegions.has(r) || owners.length === 0) problems.push(`region "${r}" not supported`);
      low = low.split(r).join(" ");
    }
    const loc = low.replace(RIGHT_AT, " ").match(LOCATION);
    if (loc) problems.push(`location "${loc[0]}" not from model`);
  }

  // R4 numbers: every number must be a model score or threshold (integers and percentages included).
  const allowed = [f.any_score, f.refer_threshold, ...f.findings.flatMap((x) => [x.p, x.thr])];
  for (const m of note.matchAll(/(?<![\w.])(\d+(?:\.\d+)?|\.\d+)(\s?%)?/g)) {
    const v = parseFloat(m[1]) / (m[2] ? 100 : 1);
    if (!allowed.some((a) => Math.abs(a - v) <= 0.011)) problems.push(`number ${m[0].trim()} not from model`);
  }

  // R5 conditions outside the five screened; R6 reassurance, treatment or certainty language.
  const fb = note.match(FORBIDDEN);
  if (fb) problems.push(`mentions "${fb[0]}", which the model does not assess`);
  const dn = note.replace(DENY_OK, " ").match(DENY);
  if (dn) problems.push(`"${dn[0]}" is not supported by the model output`);

  return { ok: problems.length === 0, problems };
}
