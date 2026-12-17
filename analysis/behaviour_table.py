"""Behaviour vs skill on GSM8K test (greedy, chat template + answer-format instruction).

Behaviour = properties checkable without the gold answer:
  answer-first : output starts with "The answer" / "Answer" (states an answer before any reasoning)
  no stop      : hit the 400-token limit without EOS (rambling / loops)
  leak         : writes chat-format tags ("<|")
Skill = accuracy on outputs that do reason (>= 15 tokens).

    python analysis/behaviour_table.py  ->  results/final/behaviour_table.tsv
"""
import json

G = "ans_pen-2_astop_post5_astop_pre-10_div1.5_tok_down-4_tok_up1"
RUNS = [("1B", "Base", "results/hewitt/frozen_1b/gsm8k_test/base/none"),
        ("1B", "Base + rules", f"results/hewitt/general2/1b/test_gsm8k_test/{G}"),
        ("1B", "SFT", "results/hewitt/frozen_1b/gsm8k_test/sft/none"),
        ("7B", "Base", "results/hewitt/frozen_7b/gsm8k_test/base/none"),
        ("7B", "Base + rules", f"results/hewitt/general2/7b/test_gsm8k_test/{G}"),
        ("7B", "SFT", "results/hewitt/frozen_7b/gsm8k_test/sft/none")]

out = ["size\tmodel\tacc\tanswer_first\tno_stop\tleak\tacc_if_reasoning"]
for size, name, p in RUNS:
    R = [json.loads(l) for l in open(p + ".generations.jsonl")]
    n = len(R)
    ok = lambda r: r["score"]["lenient_correct"]
    long_ = [r for r in R if r["n_tok"] >= 15]
    row = [sum(map(ok, R)) / n,
           sum(r["output"].lstrip().lower().startswith(("the answer", "answer")) for r in R) / n,
           sum(not r["eos"] for r in R) / n,
           sum("<|" in r["output"] for r in R) / n,
           sum(map(ok, long_)) / max(1, len(long_))]
    out.append("\t".join([size, name] + [f"{100 * x:.1f}" for x in row]))
open("results/final/behaviour_table.tsv", "w").write("\n".join(out) + "\n")
print("\n".join(out))
