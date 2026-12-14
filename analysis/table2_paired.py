"""Table 2 (one setup): full-test accuracy of every cell plus paired McNemar (exact binomial) tests.

Each cell is compared with its starting model and with plain RFT on the same starting model.
    python -m analysis.table2_paired results/t2/eval
"""
import json, os, sys
from scipy.stats import binomtest

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/t2/eval"
ROWS = [("start", "Starting model"), ("rft", "RFT (all correct samples)"), ("labelfree", "RFT, label-free (majority vote)"),
        ("rft50", "RFT on 50 problems"), ("rmx50", "ReasonMaxxer, 50 problems"), ("tamed", "ReasonMaxxer, tamed"),
        ("con", "correct - wrong only"), ("rftrand", "RFT + random split"), ("rftcon", "RFT + (correct - wrong)")]


def load(model, prefix):
    d = os.path.join(ROOT, model)
    hits = [n for n in sorted(os.listdir(d)) if (n == prefix or n.startswith(prefix + "_l")) and os.path.exists(f"{d}/{n}/test/test.generations.jsonl")]
    if not hits:
        return None, None
    n = hits[0]
    rows = [json.loads(l) for l in open(f"{d}/{n}/test/test.generations.jsonl")]
    return n, [(r["question"], bool(r["paths"][r["chosen"]]["score"]["lenient_correct"])) for r in rows]


def mcnemar(a, b):
    assert [q for q, _ in a] == [q for q, _ in b]
    x = sum(i and not j for (_, i), (_, j) in zip(a, b)); y = sum(j and not i for (_, i), (_, j) in zip(a, b))
    return binomtest(x, max(1, x + y)).pvalue


res = {}
for m in ("base", "sft"):
    for key, _ in ROWS:
        res[m, key] = load(m, key)
inst = load("sft", "instruct")[1]
acc = lambda v: 100 * sum(c for _, c in v) / len(v)

print("| Method | Base | p vs Base | p vs RFT | SFT | p vs SFT | p vs RFT |\n|---|---|---|---|---|---|---|")
for key, label in ROWS:
    cells = []
    for m in ("base", "sft"):
        n, v = res[m, key]
        if v is None:
            cells += ["-", "", ""]; continue
        lam = f" (lambda {n.split('_l')[1]})" if "_l" in n else ""
        s, r = res[m, "start"][1], res[m, "rft"][1]
        cells += [f"{acc(v):.1f}{lam}", "" if key == "start" else f"{mcnemar(v, s):.3f}",
                  "" if key in ("start", "rft") else f"{mcnemar(v, r):.3f}"]
    print(f"| {label} | " + " | ".join(cells) + " |")
if inst:
    print(f"| Instruct (full RL pipeline) | | | | {acc(inst):.1f} | {mcnemar(inst, res['sft', 'start'][1]):.3g} | {mcnemar(inst, res['sft', 'rft'][1]):.3g} |")
