"""Held-out eval: problems NOT in any training pool. Usage: python eval.py MODEL ADAPTER_DIR [OUT.json]"""
import sys, json, torch
from tasks import countdown as c
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
model_name, adapter = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else "eval.json"
key = lambda q: (tuple(sorted(q["nums"])), q["target"])
pools = set()
for st, (n, mx) in enumerate([(2, 10), (2, 20), (3, 10), (3, 20)]):
    pools |= {key(q) for q in c.make_dataset(20000, seed=1 + st, n=n, max_num=mx)}
fresh = [q for q in c.make_dataset(4000, seed=12345, n=3, max_num=20) if key(q) not in pools][:512]
tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).cuda()
model = PeftModel.from_pretrained(base, adapter).eval()
def run(problems, use_adapter, max_new=200):
    ok = fmt = 0; ex = []
    for i in range(0, len(problems), 32):
        ch = problems[i:i + 32]
        texts = [tok.apply_chat_template(c.build_chat(q), tokenize=False, add_generation_prompt=True) for q in ch]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            if use_adapter:
                out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
            else:
                with model.disable_adapter():
                    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        for o, q in zip(out, ch):
            comp = tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True)
            r, info = c.reward(comp, q); ok += info.get("solved", info["correct"]); fmt += info["format"]
            if len(ex) < 6: ex.append({"problem": q, "reward": r, "completion": comp})
    return ok / len(problems), fmt / len(problems), ex
res = {}
for who, ua in (("trained", True), ("base", False)):
    a, f, ex = run(fresh, ua)
    res[f"fresh_unseen_512/{who}"] = {"n": len(fresh), "acc": a, "fmt": f, "examples": ex}
    print("fresh_unseen_512", who, "n=%d acc=%.3f fmt=%.3f" % (len(fresh), a, f), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
