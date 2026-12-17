"""Inference-cost table: 1B Base and 1B Instruct on the fixed 500-problem GSM8K test subset.

Rows: greedy and rules G (1x, from the full-test runs, restricted to the subset), majority vote over
8 and 64 samples, and "any of 64 correct" (from scripts/passk_final.sh, T=0.7).
Vote@8 is the mean over the 8 disjoint blocks of 8 samples. Ties in a vote go to the answer seen first.
    python -m analysis.inference_cost_table
"""
import json
from collections import Counter

from evaluation.generate import subset_indices

G = "ans_pen-2_astop_post5_astop_pre-10_div1.5_tok_down-4_tok_up1"
GREEDY = {
    "olmo2-1b-base": {"none": "results/hewitt/frozen_1b/gsm8k_test/base/none",
                      "rules": f"results/hewitt/general2/1b/test_gsm8k_test/{G}"},
    "olmo2-1b-instruct": {"none": "results/hewitt/instruct_test/1b/gsm8k_test/none",
                          "rules": f"results/hewitt/instruct_test/1b/gsm8k_test/{G}"},
}


def rows(path):
    return [json.loads(l) for l in open(path)]


def vote(answers, golds_correct):
    """Majority answer among `answers` (None = no answer, never wins); return whether it is correct."""
    c = Counter(a for a in answers if a is not None)
    if not c:
        return False
    top = max(c.values())
    win = next(a for a in answers if a is not None and c[a] == top)
    return golds_correct[answers.index(win)]


def main():
    test = rows("data/gsm8k/test.jsonl")
    idx = subset_indices(len(test), 500, 0)
    out = {}
    for m, runs in GREEDY.items():
        r = {}
        for k, p in runs.items():
            g = rows(f"{p}.generations.jsonl")
            assert len(g) == len(test) and all(g[i]["question"] == test[i]["question"] for i in idx)
            r[k] = 100 * sum(g[i]["score"]["lenient_correct"] for i in idx) / len(idx)
        S = rows(f"results/final/passk/{m}/test.generations.jsonl")
        assert len(S) == 500 and all(s["question"] == test[i]["question"] for s, i in zip(S, idx))
        ans = [[p["lenient_answer"] for p in s["scores"]] for s in S]
        ok = [[bool(p["lenient_correct"]) for p in s["scores"]] for s in S]
        assert all(len(a) == 64 for a in ans)
        r["vote8"] = 100 * sum(vote(a[b:b + 8], o[b:b + 8]) for a, o in zip(ans, ok) for b in range(0, 64, 8)) / (8 * 500)
        r["vote64"] = 100 * sum(vote(a, o) for a, o in zip(ans, ok)) / 500
        r["any64"] = 100 * sum(any(o) for o in ok) / 500
        r["sample1"] = 100 * sum(sum(o) for o in ok) / (64 * 500)
        out[m] = r
    names = [("none", "Greedy", "1"), ("rules", "Greedy + rules (G)", "1"), ("sample1", "One sample (T=0.7)", "1"),
             ("vote8", "Majority vote, 8 samples", "8"), ("vote64", "Majority vote, 64 samples", "64"),
             ("any64", "Any of 64 correct (upper bound)", "64")]
    print(f"{'Method':34s} {'Cost':>5s} {'Base':>6s} {'Instruct':>8s}")
    for k, n, c in names:
        print(f"{n:34s} {c + 'x':>5s} {out['olmo2-1b-base'][k]:6.1f} {out['olmo2-1b-instruct'][k]:8.1f}")
    json.dump(out, open("results/final/inference_cost_table.json", "w"), indent=1)


if __name__ == "__main__":
    main()
