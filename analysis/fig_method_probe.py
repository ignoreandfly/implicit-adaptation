"""Teacher-force one Base + rules generation (GSM8K test #1085 by default) through 1B Base and record, at each step,
the top tokens under Base and under Base + rule set G. Feeds analysis/fig_method.py.
    CUDA_VISIBLE_DEVICES= python analysis/fig_method_probe.py 1085 results/final/fig_method_probe.json
"""
import json, sys, torch
sys.path.insert(0, ".")
from transformers import AutoModelForCausalLM, AutoTokenizer
from common.models import resolve
from common.prompts import build_prompt
from adapters.hewitt_rules import Rules
G = {"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1}
rows = {r["idx"]: r for r in map(json.loads, open("results/hewitt/general2/1b/test_gsm8k_test/ans_pen-2_astop_post5_astop_pre-10_div1.5_tok_down-4_tok_up1.generations.jsonl"))}
r = rows[int(sys.argv[1]) if len(sys.argv) > 1 else 1085]
tok_chat = AutoTokenizer.from_pretrained(resolve("olmo2-1b-sft")[0])
tok = AutoTokenizer.from_pretrained(resolve("olmo2-1b-base")[0])
m = AutoModelForCausalLM.from_pretrained(resolve("olmo2-1b-base")[0], torch_dtype=torch.float32).eval()
p = build_prompt("chat", r["question"], [], tok_chat)
pid = tok(p, add_special_tokens=False, return_tensors="pt").input_ids
oid = tok(r["output"], add_special_tokens=False, return_tensors="pt").input_ids
ids = torch.cat([pid, oid, torch.tensor([[tok.eos_token_id]])], 1)
P = pid.shape[1]
with torch.no_grad(): logits = m(ids).logits[0]
V = logits.shape[-1]
rules = Rules(G, tok, V, P, "cpu")
out = []
for t in range(P, ids.shape[1]):
    lg = logits[t-1:t].float()
    base = lg.log_softmax(-1)[0]
    ruled = rules(ids[:, :t], lg.clone())[0]
    rp = ruled.softmax(-1)
    def top(s, k=6):
        v, i = s.topk(k); return [(tok.decode([j]), round(base[j].exp().item(), 4), round(ruled[j].item() - base[j].item(), 2), round(rp[j].item(), 4)) for j in i.tolist()]
    out.append({"t": t-P, "prefix": tok.decode(ids[0, P:t])[-50:], "chosen": tok.decode([ids[0, t]]),
                "base_top": top(base), "rules_top": top(ruled),
                "eos_base_p": round(base[tok.eos_token_id].exp().item(), 4), "eos_rule_p": round(rp[tok.eos_token_id].item(), 6), "eos_shift": round((ruled-base)[tok.eos_token_id].item(), 2),
                "flip": base.argmax().item() != ruled.argmax().item()})
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else "results/final/fig_method_probe.json", "w"), indent=1)
for o in out:
    if o["flip"] or o["t"] == 0 or o["chosen"] == tok.eos_token:
        print(o["t"], repr(o["prefix"]), "->", repr(o["chosen"]), "| base", o["base_top"][:4], "| rules", o["rules_top"][:4], "| eos", o["eos_base_p"], o["eos_shift"])
