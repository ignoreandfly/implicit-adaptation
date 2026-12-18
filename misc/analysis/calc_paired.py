"""Paired McNemar (exact binomial) of rules G vs G + calculator per cell: python -m analysis.calc_paired"""
import json, glob, math
def ld(f): return {r["idx"]: r["score"]["lenient_correct"] for r in map(json.loads, open(f))}
def p(b, c):
    n = b + c; k = min(b, c)
    return min(1, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1
for d in sorted(glob.glob("misc/results/calc/*/*")):
    fs = glob.glob(d + "/*.generations.jsonl")
    g = [f for f in fs if "astop" in f and "calc1" not in f]; c = [f for f in fs if "astop" in f and "calc1" in f]
    if not g or not c: print(d, "incomplete"); continue
    G, C = ld(g[0]), ld(c[0]); ks = G.keys() & C.keys()
    b = sum(C[k] and not G[k] for k in ks); w = sum(G[k] and not C[k] for k in ks)
    print(f"{d}\tn={len(ks)}\tG {100*sum(G[k] for k in ks)/len(ks):.1f}\tG+calc {100*sum(C[k] for k in ks)/len(ks):.1f}\tfixed {b}\tbroken {w}\tp={p(b, w):.3f}")
