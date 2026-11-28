"""Score the SHIPPED browser note model (app/llm-model, ONNX Runtime, greedy) on a facts file with every
verifier version (v1, v2 deny-list, v3 allow-list = the app's), saving every note so later verifier changes can be re-scored without re-decoding.

    PYTHONNOUSERSITE=1 .venv-export/Scripts/python llm/score_shipped.py --facts llm/data/real_facts_heldout.jsonl
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from note_rules import verify, verify_v1, verify_v2  # noqa: E402


def decode_all(model_dir, rows):
    import onnxruntime as ort
    from transformers import AutoTokenizer
    onnx_dir = model_dir / "onnx"
    copied = [shutil.copy2(f, onnx_dir / f.name) for f in model_dir.iterdir() if f.is_file()]
    try:
        tok = AutoTokenizer.from_pretrained(onnx_dir)
        sess = ort.InferenceSession(str(onnx_dir / "model_q4.onnx"), providers=["CPUExecutionProvider"])
        cfg = json.loads((model_dir / "config.json").read_text())
    finally:
        for c in copied:
            Path(c).unlink()
    ins = {i.name for i in sess.get_inputs()}
    past_names = [k for k in ins if k.startswith("past_key_values")]
    names = [o.name for o in sess.get_outputs()]
    stop = {tok.convert_tokens_to_ids("<end_of_turn>"), tok.eos_token_id}
    notes = []
    for i, r in enumerate(rows):
        text = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], add_generation_prompt=True, tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        feed_ids, total, out = np.array([ids], dtype=np.int64), len(ids), []
        past = {k: np.zeros((1, cfg["num_key_value_heads"], 0, cfg["head_dim"]), np.float32) for k in past_names}
        for _ in range(160):
            o = sess.run(None, {"input_ids": feed_ids, "attention_mask": np.ones((1, total), np.int64), **past})
            nxt = int(o[names.index("logits")][0, -1].argmax())
            if nxt in stop:
                break
            out.append(nxt)
            past = {k: o[names.index(k.replace("past_key_values", "present"))] for k in past_names}
            feed_ids, total = np.array([[nxt]], dtype=np.int64), total + 1
        notes.append(tok.decode(out, skip_special_tokens=True).strip())
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", required=True)
    ap.add_argument("--model", default=str(HERE.parent / "app" / "llm-model"))
    ap.add_argument("--notes", help="re-score a saved notes file instead of decoding")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.facts, encoding="utf-8")]
    name = Path(a.facts).stem
    notes_path = Path(a.notes) if a.notes else HERE / "runs" / f"shipped_notes_{name}.jsonl"
    if a.notes:
        notes = [json.loads(l)["note"] for l in open(notes_path, encoding="utf-8")]
    else:
        notes = decode_all(Path(a.model), rows)
        with open(notes_path, "w", encoding="utf-8") as fh:
            for n in notes:
                fh.write(json.dumps({"note": n}) + "\n")
    v1 = [verify_v1(n, r["facts"])["ok"] for n, r in zip(notes, rows)]
    v2 = [verify_v2(n, r["facts"])["ok"] for n, r in zip(notes, rows)]
    v3 = [verify(n, r["facts"]) for n, r in zip(notes, rows)]
    res = {"facts": name, "n": len(rows), "verifier_v1_pass": sum(v1), "verifier_v2_pass": sum(v2),
           "verifier_v3_pass": sum(x["ok"] for x in v3),
           "newly_rejected_by_v3": [{"note": n, "problems": x["problems"]} for n, a2, x in zip(notes, v2, v3) if a2 and not x["ok"]],
           "newly_accepted_by_v3": [n for n, a2, x in zip(notes, v2, v3) if x["ok"] and not a2]}
    out = HERE / "results" / f"shipped_{name}_verifier_v3.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}))


if __name__ == "__main__":
    main()
