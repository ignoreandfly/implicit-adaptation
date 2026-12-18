"""Three-rule adapter in the form of Hewitt et al. 2024 ("Instruction Following without Instruction Tuning", Sec. 6),
adapted to step-by-step reasoning. Greedy decoding on  log p_model(w | x) + r(w, x)  (their product of experts),
with the model given the chat template (Hewitt: base model + Tulu template; OLMo 2 SFT uses the same family).

Rules (weights tuned on GSM8K dev only, then frozen):
  1. EOS with length   r(EOS) = eos_c * (len - eos_l0) / 250.  Hewitt: + 15 * len / 250 (base rambled).
                       Base OLMo stops too early ("The answer is 6."), so the ramp starts negative: EOS is
                       penalized before eos_l0 response tokens and favoured after (which also ends loops).
  2. Uniform changes   fixed scores at every step on a short hand-picked list (Hewitt: 15 tokens):
                       down `<`, `|` (chat-format leak, Hewitt's own -4 tokens), `N`/` N` (our instruction's
                       "where N is the final number" taken literally); up +1 newline, Step, First, So
                       (structure, like Hewitt's +1 markdown / newline); optional penalty on ` answer`.
  1'. Answer-tied     (alternative to 1) EOS += astop_pre until "answer is" has been written, then EOS += astop_post
                       at the end of that sentence: stopping keyed to content, not to a length tuned for one model size.
  Copy rule (optional) when the top token is a number and it is not the result after "=", +copy on number tokens
                       already in the question or response (most 1B number errors pick the wrong quantity, see
                       analysis/divergence.py).
  Opening rule (optional) at the first response token only, + open * (share of the token among first tokens of
                       correct answers - share among wrong answers), measured on heldout500 (GSM8K train) with the same
                       rules; the token-space version of COMPASS's first-token target (Dutta et al. 2026, Eq. 7).
  Calculator (optional, "calc") when the response ends in an arithmetic expression and "=", force the computed result
                       (misc/adapters/calculator.py); the model still picks the numbers and operations.
  3. Diversity         -div on every token already in the response (Hewitt -1.5). Variant div_nodigit exempts
                       tokens made only of digits / arithmetic / punctuation, since math repeats them.

    python -m adapters.hewitt_rules --model olmo2-1b-base --split dev --grid stage1 --out results/hewitt/dev
"""
import argparse, json, os, re, string, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from common.io import read_jsonl, write_json, write_jsonl
from common.models import resolve
from common.prompts import STOP_STRINGS, build_prompt, qa_prompt, truncate
from tasks.gsm8k import verify

DOWN = ["<", "|", "N", " N"]
UP = ["\n", "Step", " Step", "First", " First", "So", " So"]
ANSWER = [" answer"]
ANSWER_CAPS = ["Answer", " Answer"]          # bare prompt: Base jumps to "Answer: N" right after restating the question
# Instruct: second-guessing openers that start long "let's re-evaluate / consider rounding" detours
HEDGE = [" However", "However", " Upon", "Upon", " verify", " reconsider", " rounding", " Re", "-e"]
NLIT = ["N", " N"]                          # the instruction's "N" written literally ("The answer is N.")
DRIFT = ["Problem", " Problem", "Question", " Question"]  # bare prompt: Base drifts into new made-up problems
# ARC: Base drifts into writing new questions ("Which ...? A. ... B. ...") and re-stating the instruction ("Answer the question ...")
ARC_DRIFT = ["Which", " Which", "What", " What", "Answer", " Answer", "Question", " Question"]
LETTERS = ["A", "B", "C", "D", "E"]           # penalized only right after a newline: the start of a new choice list
ARC_INSTRUCTION = 'Answer the question step by step. End your response with "The answer is X." where X is the letter of the correct choice.'
_ARC_ANS = re.compile(r"answer is\s*:?\s*\**\s*\(?([A-E])\b")


def verify_arc(output, answer):
    """First letter after "answer is" (the committed answer, as in tasks.gsm8k.verify); else None."""
    m = _ARC_ANS.search(output)
    a = m.group(1) if m else None
    return {"strict_answer": a, "lenient_answer": a, "strict_correct": a == answer, "lenient_correct": a == answer}


CALC_STATS = {"calls": 0, "rows_changed": set()}


EXEMPT_CHARS = set(string.digits + string.punctuation + " \n\t")


def ids_of(tok, words):
    out = []
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        assert len(t) == 1, (w, t)
        out.append(t[0])
    return out


_EXEMPT = {}
_DIGIT = {}


def digit_mask(tok, V, device):
    """Tokens made only of digits (OLMo 2 splits numbers into chunks of up to 3 digits)."""
    if V not in _DIGIT:
        m = torch.zeros(V, dtype=torch.bool)
        for i in range(V):
            s = tok.decode([i])
            if s and s.isdigit():
                m[i] = True
        _DIGIT[V] = m.to(device)
    return _DIGIT[V]


def exempt_mask(tok, V, device):
    if V not in _EXEMPT:
        m = torch.zeros(V, dtype=torch.bool)
        for i in range(V):
            s = tok.decode([i])
            if s and set(s) <= EXEMPT_CHARS:
                m[i] = True
        _EXEMPT[V] = m.to(device)
    return _EXEMPT[V]


ANS_IS = (["answer", " answer", "Answer", " Answer"], " is")  # the answer statement, "... answer is X"
SENT_END = [".", ".\n", ".\n\n"]


class Rules(LogitsProcessor):
    def __init__(self, cfg, tok, V, prompt_len, device):
        self.c, self.P, self.row0 = cfg, prompt_len, 0
        self.eos = tok.eos_token_id
        self.static = torch.zeros(V, device=device)
        if cfg.get("tok_down"):
            down = [w for w in DOWN if not (cfg.get("no_n") and w.strip() == "N")]
            self.static[ids_of(tok, down)] += cfg["tok_down"]
        if cfg.get("hedge"):
            self.static[ids_of(tok, HEDGE)] += cfg["hedge"]
        if cfg.get("n_pen"):
            self.static[ids_of(tok, NLIT)] += cfg["n_pen"]
        if cfg.get("drift"):
            self.static[ids_of(tok, DRIFT)] += cfg["drift"]
        if cfg.get("arc_drift"):
            self.static[ids_of(tok, ARC_DRIFT)] += cfg["arc_drift"]
        self.a_ids = torch.tensor(ids_of(tok, ANS_IS[0]), device=device)
        self.is_id, self.end_ids = ids_of(tok, [ANS_IS[1]])[0], ids_of(tok, SENT_END)
        if cfg.get("open"):  # opening rule: first-token shift from outcome statistics (COMPASS Eq. 7, in token space)
            dp = json.load(open(cfg.get("open_file", "results/hewitt/opening/delta_p.json")))
            self.open_vec = torch.zeros(V, device=device)
            for k, v in dp.items():
                self.open_vec[int(k)] = v
        if cfg.get("open_the"):  # hand-written version: penalize "The" as the first token
            self.the_ids = ids_of(tok, ["The", " The"])
        if cfg.get("copy"):
            self.digit = digit_mask(tok, V, device)
            self.eq = torch.tensor(ids_of(tok, ["=", " ="]), device=device)
            self.sp = ids_of(tok, [" "])[0]
        self.letters, self.nl = ids_of(tok, LETTERS), ids_of(tok, ["\n"])[0]
        if cfg.get("tok_up"):
            self.static[ids_of(tok, UP)] += cfg["tok_up"]
        self.ans = ids_of(tok, ANSWER + (ANSWER_CAPS if cfg.get("ans_caps") else []))
        if cfg.get("ans_pen") and not cfg.get("ans_l0"):  # ans_l0: penalize " answer" only in the first ans_l0 tokens
            self.static[self.ans] += cfg["ans_pen"]
        self.exempt = exempt_mask(tok, V, device) if cfg.get("div_nodigit") else None
        if cfg.get("calc"):
            self.tok, self.digit_c = tok, digit_mask(tok, V, device)
            self.queue, self.block = {}, set()
            self.dollar = set(ids_of(tok, ["$", " $"]))

    def __call__(self, input_ids, scores):
        scores = scores.float().log_softmax(-1) + self.static
        n = input_ids.shape[1] - self.P  # response length so far (same for every row: left padding)
        if self.c.get("ans_pen") and self.c.get("ans_l0") and n < self.c["ans_l0"]:
            scores[:, self.ans] += self.c["ans_pen"]
        if n < self.c.get("open_n", 1):
            if self.c.get("open"):
                scores = scores + self.c["open"] * self.open_vec
            if self.c.get("open_the"):
                scores[:, self.the_ids] += self.c["open_the"]
        if self.c.get("copy") and n > 0:  # about to write a number (not a result after "="): favour numbers already in the text
            last, prev = input_ids[:, -1], input_ids[:, -2]
            after_eq = torch.isin(last, self.eq) | ((last == self.sp) & torch.isin(prev, self.eq))
            rows = self.digit[scores.argmax(-1)] & ~after_eq & ~self.digit[last]
            if rows.any():
                seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, input_ids, True) & self.digit
                scores = scores + self.c["copy"] * (seen & rows.unsqueeze(1)).float()
        if self.c.get("choice_pen") and n > 0:
            rows = input_ids[:, -1] == self.nl
            if rows.any():
                scores[rows.nonzero(as_tuple=True)[0].unsqueeze(1), torch.tensor(self.letters, device=scores.device)] += self.c["choice_pen"]
        if self.c.get("eos_c"):
            e = self.c["eos_c"] * (n - self.c["eos_l0"]) / 250.0
            if self.c.get("eos_floor"):  # Hewitt's form: EOS only ever upweighted, starting at eos_l0
                e = max(0.0, e)
            scores[:, self.eos] += e
        if self.c.get("astop_pre") or self.c.get("astop_post"):  # answer-tied stopping (replaces the length-based EOS rule)
            g = input_ids[:, self.P:]
            said = torch.zeros(g.shape[0], dtype=torch.bool, device=g.device)
            if g.shape[1] >= 2:
                said = (torch.isin(g[:, :-1], self.a_ids) & (g[:, 1:] == self.is_id)).any(1)
            scores[~said, self.eos] += self.c.get("astop_pre", 0)  # no stopping before the answer has been stated
            if g.shape[1] >= 1:  # after it, favour stopping at the end of that sentence
                at_end = said & torch.isin(g[:, -1], torch.tensor(self.end_ids, device=g.device))
                scores[at_end, self.eos] += self.c.get("astop_post", 0)
        if self.c.get("ans_late") and n >= self.c.get("eos_l0", 0):  # nudge towards stating the answer once long
            scores[:, self.ans] += self.c["ans_late"]
        if self.c.get("div") and n > 0:
            used = torch.zeros_like(scores, dtype=torch.bool)
            used.scatter_(1, input_ids[:, self.P:], True)
            if self.c.get("div_nodigit"):
                used &= ~self.exempt
            scores = scores - self.c["div"] * used.float()
        if self.c.get("calc") and n > 0:
            scores = self._calc(input_ids, scores)
        return scores

    def _calc(self, input_ids, scores):
        """Force the result of a finished arithmetic expression (see misc/adapters/calculator.py)."""
        from misc.adapters.calculator import result_for
        for b in range(input_ids.shape[0]):
            if self.queue.get(b):  # still writing a forced result
                force = self.queue[b].pop(0)
                if not self.queue[b]:
                    self.block.add(b)
            elif b in self.block:  # the step after a forced result: no digits appended to it
                self.block.discard(b)
                scores[b, self.digit_c] = float("-inf")
                continue
            else:
                tail = self.tok.decode(input_ids[b, self.P:][-40:].tolist())
                if not tail.rstrip(" $").endswith("="):
                    continue
                if not tail.rstrip().endswith("$") and int(scores[b].argmax()) in self.dollar:
                    continue  # let the model write its "$" first, then force the number
                r = result_for(tail)
                if r is None:
                    continue
                ids = self.tok.encode(r[0], add_special_tokens=False)
                CALC_STATS["calls"] += 1
                CALC_STATS["rows_changed"].add(self.row0 + b)
                force, self.queue[b] = ids[0], ids[1:]
                if not self.queue[b]:
                    self.block.add(b)
            row = torch.full_like(scores[b], float("-inf"))
            row[force] = 0.0
            scores[b] = row
        return scores


def tag(cfg):
    return "_".join(f"{k}{v}" for k, v in sorted(cfg.items())) or "none"


def run_cfg(cfg, m, tok, tok_chat, rows, args):
    if args.task == "arc":  # multiple choice: question + lettered choices + the letter-answer instruction
        content = (lambda q: q) if args.instruction == "bare" else (lambda q: f"{q}\n{ARC_INSTRUCTION}")
        prompts = [tok_chat.apply_chat_template([{"role": "user", "content": content(r["question"])}], tokenize=False,
                                                add_generation_prompt=True) for r in rows]
    elif args.format == "chat" and args.instruction == "bare":  # the question alone, no answer-format instruction
        prompts = [tok_chat.apply_chat_template([{"role": "user", "content": r["question"]}], tokenize=False,
                                                add_generation_prompt=True) for r in rows]
    elif args.format == "chat":
        prompts = [build_prompt("chat", r["question"], [], tok_chat) for r in rows]
    else:  # Base's native format: "Question: ...\nAnswer:" + optional prefix, cut at the usual stop strings
        prompts = [qa_prompt(r["question"]) + args.prefix for r in rows]
    stop = dict(stop_strings=STOP_STRINGS, tokenizer=tok) if args.format == "plain" else {}
    res = []
    steer = None
    if cfg.get("steer"):  # COMPASS activation steering (adapters/compass.py), combined with any rules in cfg
        from adapters.compass import Steerer
        steer = Steerer(m, f"results/compass/{cfg['steer']}/compass.pt", int(cfg["band"]), float(cfg["alpha"]))
    CALC_STATS.update(calls=0, rows_changed=set())
    try:
        res = _generate(cfg, m, tok, rows, prompts, stop, args)
    finally:
        if steer:
            steer.remove()
    return _metrics(res, cfg, args)


def _generate(cfg, m, tok, rows, prompts, stop, args):
    res = []
    for i in range(0, len(rows), args.batch):
        enc = tok(prompts[i:i + args.batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        P = enc.input_ids.shape[1]
        rules = Rules(cfg, tok, m.get_output_embeddings().weight.shape[0], P, "cuda")
        rules.row0 = i
        lp = LogitsProcessorList([rules])
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, logits_processor=lp,
                           eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, **stop)
        for j, r in enumerate(rows[i:i + args.batch]):
            ids = g[j, P:].tolist()
            eos = tok.eos_token_id in ids
            if eos:
                ids = ids[:ids.index(tok.eos_token_id)]
            text = tok.decode(ids)
            if args.format == "plain":
                text = truncate(text, "plain")
            res.append({"idx": i + j, "question": r["question"], "answer": r["answer"], "output": text,
                        "n_tok": len(ids), "eos": eos,
                        "score": verify_arc(text, r["answer"]) if args.task == "arc" else verify(text, r["answer"])})
    return res


def _metrics(res, cfg, args):
    n = len(res)
    met = {"acc_lenient": sum(x["score"]["lenient_correct"] for x in res) / n,
           "acc_strict": sum(x["score"].get("strict_correct", False) for x in res) / n,
           "eos_rate": sum(x["eos"] for x in res) / n, "mean_tok": sum(x["n_tok"] for x in res) / n,
           "short_rate": sum(x["n_tok"] < 15 for x in res) / n, "leak_rate": sum("<|" in x["output"] for x in res) / n,
           "calc_calls": CALC_STATS["calls"], "calc_rows": len(CALC_STATS["rows_changed"]),
           "cfg": cfg, "split": args.split, "model": args.model, "adapter": args.adapter, "n": n,
           "format": args.format, "prefix": args.prefix, "task": args.task, "instruction": args.instruction}
    return res, met


GRIDS = {
    # stage 1: no rules, each rule alone
    "stage1": [{}] + [{"eos_c": c, "eos_l0": l0} for c in (15, 30) for l0 in (30, 60, 100)]
              + [{"tok_down": -4, "tok_up": 1}, {"div": 1.5}, {"div": 1.5, "div_nodigit": 1}],
}


def stage2(best_eos):
    out = []
    for tokr in (0, 1):
        for div in ("off", "all", "nodigit"):
            for ans in (0, -2):
                c = dict(best_eos)
                if tokr: c.update(tok_down=-4, tok_up=1)
                if div != "off": c["div"] = 1.5
                if div == "nodigit": c["div_nodigit"] = 1
                if ans: c["ans_pen"] = ans
                out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmo2-1b-base")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--task", choices=["gsm8k", "arc"], default="gsm8k")
    ap.add_argument("--grid", default="stage1", help="stage1 | stage2 (uses the best EOS setting of stage 1) | json list")
    ap.add_argument("--format", choices=["chat", "plain"], default="chat")
    ap.add_argument("--prefix", default="", help="plain format only, e.g. \" Let's think step by step.\"")
    ap.add_argument("--instruction", choices=["default", "bare"], default="default",
                    help="chat only: default = question + answer-format instruction; bare = question alone")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir to merge into --model")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--max_new_tokens", type=int, default=400)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.grid == "stage1":
        grid = GRIDS["stage1"]
    elif args.grid == "stage2":
        S = [json.load(open(f)) for f in out.glob("*.metrics.json")]
        E = [s for s in S if set(s["cfg"]) == {"eos_c", "eos_l0"}]
        b = max(E, key=lambda s: s["acc_lenient"])["cfg"]
        print("best EOS setting from stage 1:", b)
        grid = stage2(b)
    else:
        grid = json.loads(args.grid)
    tok_chat = AutoTokenizer.from_pretrained(resolve("olmo2-1b-sft")[0])  # chat template only
    tok = AutoTokenizer.from_pretrained(resolve(args.model)[0]); tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(resolve(args.model)[0], torch_dtype=getattr(torch, args.dtype)).cuda().eval()
    if args.adapter:  # LoRA adapter on top of --model, merged in memory
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, args.adapter).merge_and_unload().eval()
    rows = read_jsonl(f"data/{args.task}/{args.split}.jsonl")
    summ = out / "summary.tsv"
    for cfg in grid:
        t = tag(cfg)
        if (out / f"{t}.metrics.json").exists():
            continue
        t0 = time.time()
        res, met = run_cfg(cfg, m, tok, tok_chat, rows, args)
        met["seconds"] = round(time.time() - t0)
        write_jsonl(out / f"{t}.generations.jsonl", res); write_json(out / f"{t}.metrics.json", met)
        line = f"{t}\t{met['acc_lenient']:.3f}\t{met['mean_tok']:.0f}\t{met['short_rate']:.2f}\t{met['eos_rate']:.2f}\t{met['leak_rate']:.2f}\t{met['seconds']}"
        print(line, flush=True)
        with open(summ, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
