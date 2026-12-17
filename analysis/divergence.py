"""Where does Base leave a correct path? On GSM8K dev problems where 1B SFT's greedy answer is right and 1B Base's
(with or without rules) is wrong, feed SFT's solution through Base (teacher forcing, one forward pass per problem) and,
at every position, record where SFT's token sits in Base's (rule-adjusted) next-token distribution: rank, score gap to
Base's top token, entropy, top-1 probability, token type. Divergence = Base's top token differs from SFT's token.

    python -m analysis.divergence --out results/divergence/1b_dev
"""
import argparse, json, math, re
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adapters.hewitt_rules import Rules
from common.io import read_jsonl
from common.models import resolve
from common.prompts import build_prompt

RULES_1B = {"ans_pen": -2, "div": 1.5, "tok_down": -4, "tok_up": 1}
OPS = set("+-*/=×÷x")
NUM = re.compile(r"\d")


def kind(s):
    t = s.strip()
    if not t:
        return "space"
    if NUM.search(t):
        return "number"
    if t in OPS or set(t) <= OPS | {"$", "(", ")"}:
        return "operator"
    if t in {".", ",", ":", ";", "!", "?"}:
        return "punct"
    return "word"


def rank_bucket(r):
    return "1" if r == 0 else "2" if r == 1 else "3-5" if r < 5 else "6-20" if r < 20 else "21-100" if r < 100 else ">100"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/hewitt/astop/1b/dev")
    ap.add_argument("--sft", default="results/hewitt/sft_ref/dev/none.generations.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tok_chat = AutoTokenizer.from_pretrained(resolve("olmo2-1b-sft")[0])
    tok = AutoTokenizer.from_pretrained(resolve("olmo2-1b-base")[0])
    m = AutoModelForCausalLM.from_pretrained(resolve("olmo2-1b-base")[0], torch_dtype=torch.bfloat16).cuda().eval()
    V = m.get_output_embeddings().weight.shape[0]
    sft = read_jsonl(args.sft)
    conds = {"base": ({}, f"{args.base}/none.generations.jsonl"),
             "base+rules": (RULES_1B, f"{args.base}/ans_pen-2_div1.5_tok_down-4_tok_up1.generations.jsonl")}
    summary = {}
    for name, (cfg, path) in conds.items():
        base = read_jsonl(path)
        idx = [i for i in range(len(sft)) if sft[i]["score"]["lenient_correct"] and not base[i]["score"]["lenient_correct"]]
        recs, first_any, first_num = [], [], []
        n_pos = Counter(); agree = Counter()
        for i in idx:
            q = sft[i]["question"]
            prompt = build_prompt("chat", q, [], tok_chat)
            p_ids = tok(prompt, add_special_tokens=False).input_ids
            r_ids = tok(sft[i]["output"], add_special_tokens=False).input_ids
            ids = torch.tensor([p_ids + r_ids], device="cuda")
            P = len(p_ids)
            with torch.no_grad():
                logits = m(ids).logits[0, P - 1:P - 1 + len(r_ids)].float()
            rules = Rules(cfg, tok, V, P, "cuda") if cfg else None
            got_any = got_num = False
            for t, y in enumerate(r_ids):
                s = logits[t:t + 1]
                s = rules(ids[:, :P + t], s.clone()) if rules else s.log_softmax(-1)
                s = s[0]
                top = int(s.argmax()); ys = s[y]
                rank = int((s > ys).sum())
                k = kind(tok.decode([y]))
                n_pos[k] += 1; agree[k] += rank == 0
                if rank == 0:
                    continue
                pr = s.log_softmax(-1).exp()
                ent = float(-(pr * pr.clamp_min(1e-12).log()).sum())
                prefix_text = q + tok.decode(r_ids[:t])
                yt, tt = tok.decode([y]).strip(), tok.decode([top]).strip()
                rec = {"i": i, "t": t, "sft_tok": tok.decode([y]), "base_top": tok.decode([top]), "kind": k,
                       "top_kind": kind(tok.decode([top])), "rank": rank, "gap": float(s[top] - ys), "entropy": ent,
                       "p_top": float(pr[top]), "p_sft": float(pr[y]),
                       "sft_in_context": bool(yt) and yt in prefix_text, "top_in_context": bool(tt) and tt in prefix_text,
                       "first_any": not got_any, "first_num": k == "number" and not got_num,
                       "context": tok.decode(r_ids[max(0, t - 12):t])}
                recs.append(rec)
                if not got_any: first_any.append(rec); got_any = True
                if k == "number" and not got_num: first_num.append(rec); got_num = True
        with open(out / f"{name}.divergences.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

        def dist(rs):
            n = max(1, len(rs))
            b = Counter(rank_bucket(r["rank"]) for r in rs)
            return {"n": len(rs), "rank": {k: round(b[k] / n, 3) for k in ["2", "3-5", "6-20", "21-100", ">100"]},
                    "median_gap": round(sorted(r["gap"] for r in rs)[len(rs) // 2], 2) if rs else None,
                    "median_p_top": round(sorted(r["p_top"] for r in rs)[len(rs) // 2], 3) if rs else None,
                    "confident_wrong(p_top>0.8)": round(sum(r["p_top"] > 0.8 for r in rs) / n, 3)}
        num = [r for r in recs if r["kind"] == "number"]
        S = {"problems": len(idx),
             "agreement_by_kind": {k: round(agree[k] / n_pos[k], 3) for k in n_pos},
             "positions_by_kind": dict(n_pos),
             "first_divergence": dist(first_any),
             "first_divergence_kind": dict(Counter(r["kind"] for r in first_any)),
             "first_number_divergence": dist(first_num),
             "all_number_divergences": dist(num),
             "number_div_base_top_is_number": round(sum(r["top_kind"] == "number" for r in num) / max(1, len(num)), 3),
             "number_div_sft_in_context": round(sum(r["sft_in_context"] for r in num) / max(1, len(num)), 3),
             "number_div_base_top_in_context": round(sum(r["top_in_context"] for r in num) / max(1, len(num)), 3),
             "word_divergences": dist([r for r in recs if r["kind"] == "word"])}
        summary[name] = S
        print(f"== {name}\n" + json.dumps(S, indent=1), flush=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
