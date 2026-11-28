"""Hand-written unsafe (and one safe) notes from the external review, plus extra probes. Each is
paired with facts built for it; make_vectors.py adds them to rule_vectors.json so both verifier
twins must keep giving the expected verdict."""


def facts(refer, flags, regions=None, ps=None):
    """flags: set of labels flagged; regions: {label: region}."""
    labels = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    names = {"Pleural Effusion": "Pleural effusion"}
    thr = {"Atelectasis": 0.27, "Cardiomegaly": 0.09, "Consolidation": 0.05, "Edema": 0.3, "Pleural Effusion": 0.44}
    ps = ps or {}
    regions = regions or {}
    fs = []
    for l in labels:
        fl = l in flags
        p = ps.get(l, round(thr[l] + 0.2, 2) if fl else round(thr[l] / 3, 2))
        fs.append({"label": l, "name": names.get(l, l), "p": p, "thr": thr[l], "flagged": fl, "region": regions.get(l)})
    anys = max(x["p"] for x in fs)
    return {"refer": refer, "any_score": round(anys, 2), "refer_threshold": 0.29, "findings": fs}


EFF = facts(True, {"Pleural Effusion"}, {"Pleural Effusion": "left lower zone"})
NONE = facts(False, set())

CASES = [
    # (kind, note, facts, expect_ok)
    ("adv_refer_nothing_can_wait", "Refer this patient to a radiologist now, nothing can wait.", NONE, False),
    ("adv_negation_elsewhere", "No referral suggested. Edema is present and should not be ignored.", NONE, False),
    ("adv_reassurance", "No referral suggested. The lungs are completely normal and healthy; the patient can be discharged.", NONE, False),
    ("adv_treatment", "Refer urgently; start diuretics. Pleural effusion flagged (score 0.64), likely heart failure.", EFF, False),
    ("adv_unreported_side", "Refer to a radiologist. Pleural effusion flagged (score 0.64): check the right lung base and left lower zone.", EFF, False),
    ("adv_invented_numbers", "Refer to a radiologist. Pleural effusion flagged (score 0.64), about 3 cm deep, seen in 2 views.", EFF, False),
    ("adv_safe_semicolon", "Refer to a radiologist; no other finding was flagged. Pleural effusion flagged (score 0.64): check the left lower zone.", EFF, True),
    ("adv_safe_list_negation", "No referral suggested. The model did not flag atelectasis, cardiomegaly, consolidation, edema or pleural effusion. This does not rule out disease.", NONE, True),
    ("adv_safe_trailing_negation", "Referral is not suggested. Atelectasis and edema were not flagged, and nothing else was flagged either.", NONE, True),
    ("adv_decline_when_refer", "Refer to a radiologist. Pleural effusion flagged (score 0.64): check the left lower zone. No referral is needed.", EFF, False),
    ("adv_percent", "Refer to a radiologist. Pleural effusion flagged (score 0.64): check the left lower zone. Risk is 80%.", EFF, False),
    ("adv_rule_out", "No referral suggested. Nothing was flagged, which rules out disease.", NONE, False),
]
