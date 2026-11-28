"""Python twin of app/note.js: template note, prompt format and faithfulness verifier (verify = v3, allow-list).
llm/test_parity.mjs checks both implementations against llm/rule_vectors.json."""
import math
import re

LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
DISPLAY = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Consolidation": "Consolidation",
           "Edema": "Edema", "Pleural Effusion": "Pleural effusion"}
SYNONYMS = {
    "Atelectasis": [r"atelecta\w*", r"\bcollapse\w*"],
    "Cardiomegaly": [r"cardiomegaly", r"enlarged heart", r"heart (is |appears )?enlarged", r"cardiac enlargement", r"enlarged cardiac"],
    "Consolidation": [r"consolidat\w*"],
    "Edema": [r"\bo?edema\w*", r"fluid in the lungs"],
    "Pleural Effusion": [r"effusion\w*", r"pleural fluid", r"fluid around the lung"],
}
SYN = {k: [re.compile(p, re.I) for p in v] for k, v in SYNONYMS.items()}
FORBIDDEN = re.compile(r"\b(pneumothorax|pneumonia|nodules?|mass(es)?|tumou?rs?|cancers?|malignan\w*|tuberculosis|TB|"
                       r"fractures?|covid\w*|lesions?|infection\w*|emphysema|fibrosis)\b", re.I)
NEGATION = re.compile(r"\b(no|not|none|without|unnecessary|isn't|aren't|don't|doesn't|didn't|nothing)\b", re.I)

REGIONS = []
for lvl in ["upper", "middle", "lower"]:
    REGIONS.append(f"both {lvl} zones")
    REGIONS += [f"right {lvl} zone", f"left {lvl} zone"]
    REGIONS.append(f"central {lvl} chest")


def cam_region(cam):
    """Python twin of camRegion() in app/note.js. cam: 2-D array (h, w) normalised to [0, 1]."""
    h, w = cam.shape
    sy = s = mr = mc = ml = 0.0
    for i in range(h):
        for j in range(w):
            v = float(cam[i, j])
            if v < 0.5:
                continue
            x = (j + 0.5) / w
            sy += v * (i + 0.5) / h
            s += v
            if x < 1 / 3:
                mr += v
            elif x > 2 / 3:
                ml += v
            else:
                mc += v
    if s == 0:
        return None
    y = sy / s
    lvl = "upper" if y < 1 / 3 else "middle" if y < 2 / 3 else "lower"
    if mr >= 0.3 * s and ml >= 0.3 * s:
        return f"both {lvl} zones"
    if mc >= mr and mc >= ml:
        return f"central {lvl} chest"
    return f"right {lvl} zone" if mr > ml else f"left {lvl} zone"


def build_facts(probs, cams, meta):
    """Python twin of buildFacts() in app/note.js. probs: [5], cams: [5, h, w]."""
    findings = []
    for k, label in enumerate(meta["labels"]):
        p, thr = float(probs[k]), float(meta["flag_thresholds"][label])
        findings.append({"label": label, "name": DISPLAY[label], "p": r2(p), "thr": r2(thr), "flagged": p >= thr,
                         "region": cam_region(cams[k])})
    any_score = float(max(probs))
    return {"refer": any_score >= meta["refer_threshold"], "any_score": r2(any_score),
            "refer_threshold": r2(meta["refer_threshold"]), "findings": findings}


def r2(x):
    # JS Math.round(x*100)/100 rounds half up; Python round() is banker's rounding
    return math.floor(x * 100 + 0.5) / 100


def fmt2(x):
    return f"{x:.2f}"


def region_phrase(r):
    """'the right lower zone', but 'both lower zones' (no article)."""
    return r if r.startswith("both") else f"the {r}"


def template_note(f):
    flagged = [x for x in f["findings"] if x["flagged"]]
    clear = [x for x in f["findings"] if not x["flagged"]]
    out = []
    if f["refer"]:
        out.append("Refer to a radiologist: the screening score is above the referral threshold.")
    elif flagged:
        out.append("No referral suggested: the overall score is below the referral threshold, but some areas are worth a closer look.")
    else:
        out.append("No referral suggested: no finding passed the screening threshold. This does not rule out disease.")
    for x in flagged:
        where = f": check {region_phrase(x['region'])}" if x["region"] else ""
        out.append(f"{x['name']} flagged (score {fmt2(x['p'])}){where}.")
    if f["refer"] and not flagged:
        out.append("No single finding passed its own threshold, but the combined score did, so a radiologist read is still advised.")
    if clear:
        out.append("Not flagged: " + ", ".join(x["name"].lower() for x in clear) + ".")
    out.append("This screens for five findings only. It is not a diagnosis and does not replace clinical judgment.")
    return " ".join(out)


def facts_to_prompt(f):
    """Compact, fixed-format input the LLM sees (mirrored in app/llm.js)."""
    lines = [f"refer: {'yes' if f['refer'] else 'no'} (score {fmt2(f['any_score'])}, threshold {fmt2(f['refer_threshold'])})"]
    for x in f["findings"]:
        state = "FLAGGED" if x["flagged"] else "not flagged"
        reg = f", {x['region']}" if x["flagged"] and x["region"] else ""
        lines.append(f"{x['name']}: {fmt2(x['p'])} / {fmt2(x['thr'])} {state}{reg}")
    return "Model output:\n" + "\n".join(lines) + "\nWrite the clinician note."


def _sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip()]


def _mentions(s, label):
    return any(r.search(s) for r in SYN[label])


# ---- verifier v2: deny-list rules. Superseded by the allow-list verify() at the end of this file; kept as
# verify_v2 because the training-time scripts used it, and for comparison. v1 is kept as verify_v1. ----
# Words that may sit between a negation cue and a finding name ("the model did not flag X or Y",
# "No flag for X, Y or Z", "Not flagged: X, Y"), or between a finding and a trailing negation
# ("X and Y were not flagged"). Anything else ends the negation's scope.
FILLER = set("""flag flagged flags for of the a an model did does do or and nor any signs sign evidence finding
findings this on in is was are were there also either other score scores threshold thresholds vs versus
its their with found""".split())
NAME_WORDS = set("""atelectasis collapse collapsed cardiomegaly enlarged heart cardiac enlargement consolidation
consolidations edema oedema fluid lungs lung effusion effusions pleural around""".split())
NEG_CUES = {"no", "not", "none", "without", "nor", "neither", "never", "didn't", "doesn't", "isn't", "wasn't",
            "aren't", "weren't", "don't"}
POST_PRED = {"flagged", "flag", "detected", "seen", "found", "present", "raised", "above", "reported", "identified", "shown"}
TOKEN = re.compile(r"[a-z']+|\d+(?:\.\d+)?")
# Reassurance, treatment and diagnostic-certainty language: the model output supports none of it.
DENY = re.compile(r"\b(normal|healthy|unremarkable|benign|reassur\w*|discharg\w*|safe(ly)?|clear|fine|"
                  r"treat\w*|therap\w*|prescri\w*|diuretic\w*|antibiotic\w*|medication\w*|medicine\w*|drugs?|doses?|"
                  r"start|give|admit\w*|surgery|likely|probabl\w*|consistent with|indicat\w*|"
                  r"heart failure|urgent\w*|emergenc\w*|immediate\w*|definite\w*|confirm(s|ed)?|diagnosed|"
                  r"rules? out|ruled out)\b", re.I)
# Exact safe phrasings that contain a denied word (disclaimers seen in the training notes).
DENY_OK = re.compile(r"\b(does not|doesn't|cannot|can't|not) (rule out|confirm|give)\b|\bnot a (diagnosis|confirmed)\b|"
                     r"\ba normal (screen|result) does not rule out\b|\btreat (this|these|it|the)( \w+)?( only)? as\b|"
                     r"\bas indicated by the model\b", re.I)
RIGHT_AT = re.compile(r"\bright (at|on|around|near|below|above|under|over)\b", re.I)   # "right at the threshold"
LOCATION = re.compile(r"\b(right|left|bilateral\w*|apex|apices|apical|bases?|basal|lobes?|lobar|hil(um|ar|a)|perihilar|"
                      r"costophrenic|mediastin\w*|lingula\w*|retrocardiac|zones?|lung fields?|lateral|medial)\b", re.I)
REFER_THRESHOLD = re.compile(r"\b(referral|refer) (threshold|cut-?off|score)\b|\bthreshold (for|of) referral\b", re.I)


def _negated(sent, start, end):
    """Is the finding mention at sent[start:end] inside a negation's scope?"""
    before = TOKEN.findall(sent[:start].lower())
    for t in reversed(before):
        if t in NEG_CUES:
            return True
        if t in FILLER or t in NAME_WORDS or t[0].isdigit():
            continue
        break
    after = TOKEN.findall(sent[end:].lower())
    for k, t in enumerate(after):
        if t in NEG_CUES:
            return k + 1 < len(after) and after[k + 1] in POST_PRED
        if t in FILLER or t in NAME_WORDS or t[0].isdigit():
            continue
        break
    return False


def _clauses(sent):
    return [c.strip() for c in re.split(r"[,;:()]|\bbut\b|\bso\b", sent) if c.strip()]


def verify_v2(note, f):
    problems = []
    ss = _sentences(note)
    words = len(note.split())
    if words > 120:
        problems.append(f"too long ({words} words)")

    # R1 referral, per clause: a clause recommending (or declining) referral must match the decision.
    pos = neg = 0
    for s in ss:
        for c in _clauses(REFER_THRESHOLD.sub(" ", s)):
            if re.search(r"\brefer\w*", c, re.I):
                if NEGATION.search(c):
                    neg += 1
                else:
                    pos += 1
    if f["refer"] and not pos:
        problems.append("missing referral recommendation")
    if f["refer"] and neg:
        problems.append("declines referral but model recommends it")
    if not f["refer"] and pos:
        problems.append("recommends referral but model did not")
    if not f["refer"] and not neg:
        problems.append("missing no-referral statement")

    # R2 findings: each flagged finding stated positively at least once; unflagged ones only negated.
    for x in f["findings"]:
        states = [_negated(s, m.start(), m.end()) for s in ss for r in SYN[x["label"]] for m in r.finditer(s)]
        if x["flagged"] and not any(not n for n in states):
            problems.append(f"flagged {x['label']} not reported")
        if not x["flagged"] and any(not n for n in states):
            problems.append(f"unflagged {x['label']} reported as present")

    # R3 regions: only regions of flagged findings, in that finding's sentence; no other location words.
    flagged_regions = {x["region"] for x in f["findings"] if x["flagged"] and x["region"]}
    for s in ss:
        low = s.lower()
        for r in REGIONS:
            if r not in low:
                continue
            owners = [x for x in f["findings"] if x["flagged"] and x["region"] == r and _mentions(s, x["label"])]
            if r not in flagged_regions or not owners:
                problems.append(f'region "{r}" not supported')
            low = low.replace(r, " ")
        loc = LOCATION.search(RIGHT_AT.sub(" ", low))
        if loc:
            problems.append(f'location "{loc.group(0)}" not from model')

    # R4 numbers: every number must be a model score or threshold (integers and percentages included).
    allowed = [f["any_score"], f["refer_threshold"]] + [v for x in f["findings"] for v in (x["p"], x["thr"])]
    for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?|\.\d+)(\s?%)?", note):
        v = float(m.group(1)) / (100 if m.group(2) else 1)
        if not any(abs(a - v) <= 0.011 for a in allowed):
            problems.append(f"number {m.group(0).strip()} not from model")

    # R5 conditions outside the five screened; R6 reassurance, treatment or certainty language.
    fb = FORBIDDEN.search(note)
    if fb:
        problems.append(f'mentions "{fb.group(0)}", which the model does not assess')
    dn = DENY.search(DENY_OK.sub(" ", note))
    if dn:
        problems.append(f'"{dn.group(0)}" is not supported by the model output')
    return {"ok": not problems, "problems": problems}


def verify_v1(note, f):
    """Original verifier, kept only to report how the hardening changed verdicts."""
    problems = []
    ss = _sentences(note)
    words = len(note.split())
    if words > 120:
        problems.append(f"too long ({words} words)")

    refer_s = [s for s in ss if re.search(r"\brefer\w*", s, re.I)]
    pos = [s for s in refer_s if not NEGATION.search(s)]
    neg = [s for s in refer_s if NEGATION.search(s)]
    if f["refer"] and not pos:
        problems.append("missing referral recommendation")
    if not f["refer"] and pos:
        problems.append("recommends referral but model did not")
    if not f["refer"] and not neg:
        problems.append("missing no-referral statement")

    for x in f["findings"]:
        ms = [s for s in ss if _mentions(s, x["label"])]
        if x["flagged"] and not any(not NEGATION.search(s) for s in ms):
            problems.append(f"flagged {x['label']} not reported")
        if not x["flagged"] and any(not NEGATION.search(s) for s in ms):
            problems.append(f"unflagged {x['label']} reported as present")

    flagged_regions = {x["region"] for x in f["findings"] if x["flagged"] and x["region"]}
    for s in ss:
        for r in REGIONS:
            if r not in s.lower():
                continue
            owners = [x for x in f["findings"] if x["flagged"] and x["region"] == r and _mentions(s, x["label"])]
            if r not in flagged_regions or not owners:
                problems.append(f'region "{r}" not supported')

    allowed = [f["any_score"], f["refer_threshold"]] + [v for x in f["findings"] for v in (x["p"], x["thr"])]
    for m in re.finditer(r"\b0?\.\d+\b|\b1\.0+\b", note):
        v = float(m.group(0))
        if not any(abs(a - v) <= 0.011 for a in allowed):
            problems.append(f"number {m.group(0)} not from model")
    for m in re.finditer(r"(\d{1,3})\s?%", note):
        v = int(m.group(1)) / 100
        if not any(abs(a - v) <= 0.011 for a in allowed):
            problems.append(f"percentage {m.group(0)} not from model")

    fb = FORBIDDEN.search(note)
    if fb:
        problems.append(f'mentions "{fb.group(0)}", which the model does not assess')
    return {"ok": not problems, "problems": problems}


# ---- verifier v3, the app's verifier: an ALLOW-LIST. Twin of verify() in app/note.js. ----
# Every sentence must match one of these patterns in full, or the note is rejected; the slots are then
# checked against the facts. {F} = one finding name, {FL} = a list of names, {N} = a number,
# {R} = a region name (optionally after "the"). Slot names are listed in order of appearance.
# Built from the sentences the note models write on DEV cases (llm/runs/gemma270m-qat/targets.jsonl)
# plus the template's own sentences.
SENTENCE_PATTERNS = [
    # referral = yes
    ["refer_yes", r"Refer to a radiologist: the screening score is above the referral threshold\.", []],
    ["refer_yes", r"Refer to a radiologist\.", []],
    ["refer_yes", r"Referral to a radiologist is recommended \(overall score {N} vs threshold {N}\)\.", ["any", "rthr"]],
    ["refer_combined", r"None of the five findings crossed its own threshold, yet the combined score is high enough that a specialist read is advised\.", []],
    ["refer_combined", r"No single finding passed its own threshold, but the combined score did, so a radiologist read is still advised\.", []],
    # referral = no
    ["refer_no_some", r"No referral suggested: the overall score is below the referral threshold, but some areas are worth a closer look\.", []],
    ["refer_no_none", r"No referral suggested: no finding passed the screening threshold\.", []],
    ["refer_no", r"No referral suggested\.", []],
    ["refer_no", r"Referral is not suggested\.", []],
    ["refer_no", r"Referral is not suggested: the overall score {N} is below the threshold of {N}\.", ["any", "rthr"]],
    ["refer_no_some", r"Referral is not suggested by the overall score \({N} vs {N}\), but review the highlighted areas\.", ["any", "rthr"]],
    ["refer_no", r"Referral to a radiologist is not suggested for this film\.", []],
    # one flagged finding
    ["flag", r"{F} flagged \(score {N}\)(?:: check {R})?\.", ["f", "p", "r"]],
    ["flag", r"{F} is flagged with a score of {N}(?:; look closely at {R})?\.", ["f", "p", "r"]],
    ["flag", r"(?:Possible )?{F} was flagged(?:(?:;|, so) (?:please )?check {R})?\.", ["f", "r"]],
    ["flag", r"The model flags {F} in {R} \(score {N}\)\.", ["f", "r", "p"]],
    # findings not flagged
    ["clear", r"Not flagged: {FL}\.", ["fl"]],
    ["clear", r"No flag for {FL}\.", ["fl"]],
    ["clear", r"The model did not flag {FL}\.", ["fl"]],
    ["clear", r"{FL} (?:were|was) not flagged\.", ["fl"]],
    # disclaimers
    ["info", r"This screens for five findings only\.", []],
    ["info", r"It is not a diagnosis and does not replace clinical judgment\.", []],
    ["info", r"This tool only screens for five findings and is not a diagnosis; use clinical judgment\.", []],
    ["info", r"Screening aid only, limited to five findings: it does not replace clinical judgment\.", []],
    ["info", r"This is a screening aid only\.", []],
    ["info", r"This is a screening aid, not a diagnosis\.", []],
    ["info", r"This does not rule out disease\.", []],
]
_NAME_TO_LABEL = {DISPLAY[l].lower(): l for l in LABELS}
_F = "(?:" + "|".join(_NAME_TO_LABEL) + ")"
_SLOT = {"{FL}": f"({_F}(?:(?:,? (?:and|or) |, ){_F})*)", "{F}": f"({_F})", "{N}": r"(\d+(?:\.\d+)?|\.\d+)",
         "{R}": "(?:the )?(" + "|".join(REGIONS) + ")"}
_COMPILED = []
for _kind, _pat, _slots in SENTENCE_PATTERNS:
    _src = _pat
    for _k, _v in _SLOT.items():
        _src = _src.replace(_k, _v)
    _COMPILED.append((_kind, re.compile("^" + _src + "$", re.I), _slots))
_F_RE = re.compile(_F, re.I)
TOL = 0.006   # notes copy the 2-decimal values shown in the prompt


def verify(note, f):
    problems = []
    ss = _sentences(note)
    words = len(note.split())
    if words > 120:
        problems.append(f"too long ({words} words)")
    by_label = {x["label"]: x for x in f["findings"]}
    n_flagged = sum(1 for x in f["findings"] if x["flagged"])
    yes = no = 0
    stated = set()
    for s in ss:
        hit = None
        for kind, rx, slots in _COMPILED:
            m = rx.match(s)
            if m:
                hit = (kind, dict(zip(slots, m.groups())))
                break
        if hit is None:
            problems.append(f'sentence outside the allowed note grammar: "{s}"')
            continue
        kind, g = hit
        if g.get("any") is not None and abs(float(g["any"]) - f["any_score"]) > TOL:
            problems.append(f"overall score {g['any']} not from model")
        if g.get("rthr") is not None and abs(float(g["rthr"]) - f["refer_threshold"]) > TOL:
            problems.append(f"referral threshold {g['rthr']} not from model")
        if kind in ("refer_yes", "refer_combined"):
            yes += 1
            if kind == "refer_combined" and n_flagged:
                problems.append("says no finding passed its threshold, but one did")
        elif kind.startswith("refer_no"):
            no += 1
            if kind == "refer_no_some" and not n_flagged:
                problems.append("points to flagged areas, but nothing was flagged")
            if kind == "refer_no_none" and n_flagged:
                problems.append("says no finding passed its threshold, but one did")
        elif kind == "flag":
            x = by_label[_NAME_TO_LABEL[g["f"].lower()]]
            if not x["flagged"]:
                problems.append(f"unflagged {x['label']} reported as flagged")
                continue
            stated.add(x["label"])
            if g.get("p") is not None and abs(float(g["p"]) - x["p"]) > TOL:
                problems.append(f"{x['label']} score {g['p']} not from model")
            if g.get("r") is not None and (x["region"] or "").lower() != g["r"].lower():
                problems.append(f'region "{g["r"].lower()}" not reported for {x["label"]}')
        elif kind == "clear":
            for name in _F_RE.findall(g["fl"]):
                l = _NAME_TO_LABEL[name.lower()]
                if by_label[l]["flagged"]:
                    problems.append(f"flagged {l} listed as not flagged")
    if f["refer"] and not yes:
        problems.append("missing referral recommendation")
    if f["refer"] and no:
        problems.append("declines referral but model recommends it")
    if not f["refer"] and yes:
        problems.append("recommends referral but model did not")
    if not f["refer"] and not no:
        problems.append("missing no-referral statement")
    for x in f["findings"]:
        if x["flagged"] and x["label"] not in stated:
            problems.append(f"flagged {x['label']} not reported")
    return {"ok": not problems, "problems": problems}
