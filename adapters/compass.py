"""COMPASS (Dutta, Thopalli, Narayanaswamy 2026, arXiv 2610.07469) for OLMo 2, following the paper and, where the
paper is silent, the authors' code (github.com/pratyay2510/COMPASS):

  fit     theta_l^h = unit(mean a_l^h | correct - mean a_l^h | incorrect)                         (Eq. 3)
          a_l^h = input of self_attn.o_proj (head slice) at the last prompt token
          sigma_l^h = std over the fitting pool of <a_l^h, theta_l^h> (ddof 1)                    (Eq. 4)
          dp = hist(argmax next token at the last prompt position | correct)
               - hist(... | incorrect), 256 + 256 prompts                                           (Eq. 7)
          s_l^h = <W_U^T dp, W_O^{l,h} sigma theta>  (no final norm, as in the code)               (Eqs. 8-9)
          layer mass = sum of positive scores; elbow = lowest layer of the suffix with mass >= 0.35 max;
          nested bands [lo, last] for lo >= elbow; top K = 8 heads per band; alpha ladder: geomspace(8, 32, 5)
          on the widest band, other bands at matched dose (dose = alpha * sum ||W_O sigma theta||).
  steer   x[:, -1] += alpha * rate * sigma * theta at the selected heads' slice of the o_proj input, on every forward;
          rate 1 on the prompt pass, then max(cosine ramp-down over 50 decode steps, 0.5)  (code; Eq. 5)

Our adaptation: OLMo 2 Base, our report prompt (chat template + answer-format instruction) for calibration and
evaluation (the paper calibrates on its evaluation prompt), optional rules (fit on the rule-adapted model), grading
by our final-answer checker (no LLM restatement pass).

    python -m adapters.compass fit --gens <pool generations.jsonl> --rules '{...}' --out results/compass/<name>
"""
import argparse, json, math, random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adapters.hewitt_rules import Rules
from common.io import read_jsonl
from common.models import resolve
from common.prompts import build_prompt

K, ELBOW_FRAC, ANCHOR_ALPHAS, N_ALPHA, N_TARGET = 8, 0.35, (8.0, 32.0), 5, 256
RAMPDOWN, RAMP_FLOOR = 50.0, 0.5


def o_projs(m):
    return [layer.self_attn.o_proj for layer in m.model.layers]


@torch.no_grad()
def last_token_heads(m, tok, prompts, batch=16):
    """o_proj input at the last prompt token: (n, layers, heads*head_dim), plus next-token logits there."""
    acts, logits, store = [], [], {}
    hooks = [p.register_forward_pre_hook(lambda mod, args, i=i: store.__setitem__(i, args[0][:, -1].float().cpu()))
             for i, p in enumerate(o_projs(m))]
    try:
        for i in range(0, len(prompts), batch):
            enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            out = m(**enc)
            acts.append(torch.stack([store[j] for j in range(len(hooks))], 1))
            logits.append(out.logits[:, -1].float().cpu())
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(acts), torch.cat(logits)


def fit(args):
    rules = json.loads(args.rules) if args.rules else {}
    tok_chat = AutoTokenizer.from_pretrained(resolve("olmo2-1b-sft")[0])
    tok = AutoTokenizer.from_pretrained(resolve(args.model)[0]); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(resolve(args.model)[0], torch_dtype=torch.bfloat16).cuda().eval()
    cfg = m.config; L, H = cfg.num_hidden_layers, cfg.num_attention_heads; dh = cfg.hidden_size // H
    G = [r for r in read_jsonl(args.gens) if r["eos"]]  # truncated generations are dropped from the fit
    pos = [r for r in G if r["score"]["lenient_correct"]]; neg = [r for r in G if not r["score"]["lenient_correct"]]
    rng = random.Random(0)
    if args.per_class > 0:  # balanced fitting pool (paper, GSM8K: 800 + 800)
        n = min(args.per_class, len(pos), len(neg))
        pos, neg = rng.sample(pos, n), rng.sample(neg, n)
    else:                   # all rows, unbalanced (paper, SVAMP: the 400 train rows; authors' code: balanced_only=False)
        n = min(len(pos), len(neg))
    print(f"fitting pool: {len(pos)} correct + {len(neg)} incorrect", flush=True)
    prompt = lambda r: build_prompt("chat", r["question"], [], tok_chat)
    A, _ = last_token_heads(m, tok, [prompt(r) for r in pos + neg])
    A = A.view(len(pos) + len(neg), L, H, dh)
    y = torch.tensor([1] * len(pos) + [0] * len(neg))
    diff = A[y == 1].mean(0) - A[y == 0].mean(0)                       # (L, H, dh)
    theta = diff / diff.norm(dim=-1, keepdim=True)                     # Eq. 3
    proj = torch.einsum("nlhd,lhd->nlh", A, theta)
    sigma = proj.std(0, unbiased=True)                                 # Eq. 4

    # Eq. 7: first-token target from the (rule-adjusted) next-token argmax at the last prompt position
    rp = random.Random(42)
    tp, tn = rp.sample(pos, min(N_TARGET, n)), rp.sample(neg, min(N_TARGET, n))
    V = m.get_output_embeddings().weight.shape[0]
    dp = torch.zeros(V)
    for rows, sign in ((tp, 1), (tn, -1)):
        ps = [prompt(r) for r in rows]
        _, lg = last_token_heads(m, tok, ps)
        if rules:  # the steered model decodes with the rules, so its first token is the rule-adjusted argmax
            ids = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).input_ids.cuda()
            lg = Rules(rules, tok, V, ids.shape[1], "cuda")(ids, lg.cuda()).cpu()
        hist = torch.bincount(lg.argmax(-1), minlength=V).float()
        dp += sign * hist / hist.sum()

    # Eqs. 8-9: s = <W_U^T dp, W_O^{l,h} sigma theta>
    WU = m.get_output_embeddings().weight.float().cpu()                # (V, d)
    u = dp @ WU                                                        # (d,)
    score, dnorm = torch.zeros(L, H), torch.zeros(L, H)
    for l, p in enumerate(o_projs(m)):
        W = p.weight.float().cpu()                                     # (d, H*dh)
        for h in range(H):
            delta = W[:, h * dh:(h + 1) * dh] @ (theta[l, h] * sigma[l, h])
            score[l, h] = u @ delta; dnorm[l, h] = delta.norm()
    mass = score.clamp_min(0).sum(1)
    lo = L - 1
    while lo - 1 >= 0 and mass[lo - 1] >= ELBOW_FRAC * mass.max():
        lo -= 1
    bands = []
    for b in range(lo, L):
        cand = [(float(score[l, h]), l, h) for l in range(b, L) for h in range(H)]
        top = sorted(cand, key=lambda x: -x[0])[:K]
        bands.append({"band": f"{b}-{L - 1}", "heads": [(l, h) for _, l, h in top],
                      "dose_per_alpha": float(sum(dnorm[l, h] for _, l, h in top))})
    doses = [bands[0]["dose_per_alpha"] * a for a in np.geomspace(*ANCHOR_ALPHAS, N_ALPHA)]
    grid = [(bi, round(float(d) / b["dose_per_alpha"], 2)) for bi, b in enumerate(bands) for d in doses]
    torch.save({"theta": theta, "sigma": sigma, "score": score, "mass": mass, "bands": bands, "grid": grid,
                "dp_top": [(tok.decode([int(i)]), float(dp[i])) for i in dp.abs().argsort(descending=True)[:10]],
                "rules": rules, "n_per_class": n, "model": args.model}, f"{args.out}/compass.pt")
    print("mass by layer:", [round(float(x), 2) for x in mass])
    print("elbow layer:", lo, "bands:", [b["band"] for b in bands])
    print("top first-token target:", [(t, round(v, 3)) for t, v in
                                      [(tok.decode([int(i)]), float(dp[i])) for i in dp.abs().argsort(descending=True)[:6]]])
    print("grid (band index, alpha):", grid, flush=True)


class Steerer:
    """Adds alpha * rate * sigma * theta to the selected heads' slice of the o_proj input at the last position."""

    def __init__(self, m, path, band, alpha):
        S = torch.load(path, weights_only=False)
        L, H, dh = S["theta"].shape
        vec = torch.zeros(L, H * dh)
        for l, h in S["bands"][band]["heads"]:
            vec[l, h * dh:(h + 1) * dh] = S["theta"][l, h] * S["sigma"][l, h]
        dtype = next(m.parameters()).dtype
        self.vec = vec.to("cuda", dtype); self.alpha = alpha; self.steps = {}
        self.handles = [p.register_forward_pre_hook(self._hook(l)) for l, p in enumerate(o_projs(m)) if vec[l].any()]

    def _hook(self, l):
        def hook(mod, args):
            x = args[0]
            if x.shape[1] == 1:  # decode step: cosine ramp-down over 50 steps, floor 0.5
                s = self.steps.get(l, 0); self.steps[l] = s + 1
                rate = max(0.5 * (math.cos(math.pi * min(s, RAMPDOWN) / RAMPDOWN) + 1), RAMP_FLOOR)
            else:                # prompt pass: full strength, reset the ramp
                self.steps[l] = 0; rate = 1.0
            x = x.clone(); x[:, -1, :] += self.alpha * rate * self.vec[l]
            return (x,) + tuple(args[1:])
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--model", default="olmo2-1b-base")
    f.add_argument("--gens", required=True)
    f.add_argument("--rules", default="")
    f.add_argument("--per_class", type=int, default=800, help="0 = use every non-truncated row, unbalanced")
    f.add_argument("--out", required=True)
    args = ap.parse_args()
    import os; os.makedirs(args.out, exist_ok=True)
    fit(args)


if __name__ == "__main__":
    main()
