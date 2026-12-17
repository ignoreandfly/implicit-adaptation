"""Figure: GSM8K accuracy vs. samples per problem for 1B Base and Instruct (500 test problems, T=0.7).
Dashed: at least one of k correct (unbiased estimate from 64 samples). Solid: majority vote over k
(mean over the 64/k disjoint groups of k). Dotted: greedy accuracy on the same 500 problems.
    python -m analysis.fig_passk     -> results/final/fig_passk.pdf
"""
import json
from math import comb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.inference_cost_table import vote

K = [1, 2, 4, 8, 16, 32, 64]
MODELS = [("olmo2-1b-base", "Base", "#4C72B0"), ("olmo2-1b-instruct", "Instruct", "#DD8452")]


def main():
    greedy = json.load(open("results/final/inference_cost_table.json"))
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for m, name, c in MODELS:
        S = [json.loads(l) for l in open(f"results/final/passk/{m}/test.generations.jsonl")]
        ans = [[p["lenient_answer"] for p in s["scores"]] for s in S]
        ok = [[bool(p["lenient_correct"]) for p in s["scores"]] for s in S]
        n = len(S)
        anyk = [100 * sum(1 - comb(64 - sum(o), k) / comb(64, k) for o in ok) / n for k in K]
        vk = [100 * sum(vote(a[b:b + k], o[b:b + k]) for a, o in zip(ans, ok) for b in range(0, 64, k)) / (n * 64 // k)
              for k in K]
        ax.plot(K, anyk, "--", color=c, marker="o", ms=3)
        ax.plot(K, vk, "-", color=c, marker="o", ms=3, label=name)
        ax.axhline(greedy[m]["none"], color=c, ls=":", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(K, [str(k) for k in K])
    ax.set_xlabel("Samples per problem")
    ax.set_ylabel("GSM8K accuracy (%)")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig("results/final/fig_passk.pdf")
    fig.savefig("results/final/fig_passk.png", dpi=200)


if __name__ == "__main__":
    main()
