"""Response tuning vs instruction tuning, after Hewitt et al. 2024 Sec. 4 (adapted to reasoning).

  instruction : min -log p(solution | question)        chat template, user turn = the question
  response    : min -log p(solution | empty string)    chat template, user turn = "" (Hewitt eq. 2)

Data: GSM8K training problems with their gold solutions ("... Therefore, the answer is N."), the first --n of
train.jsonl (Hewitt: LIMA, 1,030 examples). Loss on the response tokens and the closing EOS only.
Hewitt's settings: all parameters, Adam, lr 3e-6 for OLMo, cosine decay to 0 with 10% linear warmup, batch 64,
a sweep over 5/7/10/15/20 epochs taking the final epoch. fp32 master weights, bf16 autocast.

    python -m train.response_tune --mode response --epochs 10 --out CKPT
"""
import argparse, math, random, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.io import read_jsonl, write_json
from common.models import resolve


def build(tok_chat, tok, rows, mode, max_len):
    ex = []
    for r in rows:
        user = r["question"] if mode == "instruction" else ""
        prompt = tok_chat.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        full = tok_chat.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": r["solution"]}],
                                            tokenize=False)
        assert full.startswith(prompt), (prompt, full)
        p = tok(prompt, add_special_tokens=False).input_ids
        f = tok(full, add_special_tokens=False).input_ids[:max_len]
        labels = [-100] * len(p) + f[len(p):]
        ex.append((f, labels[:len(f)]))
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmo2-1b-base")
    ap.add_argument("--mode", choices=["response", "instruction"], required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--lr", type=float, default=None, help="default: 3e-6 full (Hewitt, OLMo), 1e-4 LoRA (repo RFT)")
    ap.add_argument("--lora", type=int, default=0, help="LoRA rank (alpha = 2 * rank, attention projections, as in "
                    "train/rft_lora.py); 0 = full finetuning. LoRA: frozen bf16 base, adapter saved only")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    hf = resolve(a.model)[0]
    tok_chat = AutoTokenizer.from_pretrained(resolve("olmo2-1b-sft")[0])
    tok = AutoTokenizer.from_pretrained(hf)
    rows = read_jsonl("data/gsm8k/train.jsonl")[:a.n]
    ex = build(tok_chat, tok, rows, a.mode, a.max_len)
    if a.lr is None:
        a.lr = 1e-4 if a.lora else 3e-6
    if a.lora:
        from peft import LoraConfig, get_peft_model
        m = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.bfloat16).cuda()
        m.gradient_checkpointing_enable(); m.enable_input_require_grads()
        m = get_peft_model(m, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.0, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        for n_, p_ in m.named_parameters():
            if p_.requires_grad:
                p_.data = p_.data.float()
    else:
        m = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.float32).cuda()
        m.gradient_checkpointing_enable()
    m.config.use_cache = False; m.train()
    opt = torch.optim.AdamW([p_ for p_ in m.parameters() if p_.requires_grad], lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    steps_per_epoch = math.ceil(len(ex) / a.batch); total = steps_per_epoch * a.epochs; warm = int(a.warmup * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm
                                              else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    log, step, t0 = [], 0, time.time()
    for ep in range(a.epochs):
        order = list(range(len(ex))); random.shuffle(order)
        for b0 in range(0, len(order), a.batch):
            batch = [ex[i] for i in order[b0:b0 + a.batch]]
            n_tok = sum(sum(l != -100 for l in y) for _, y in batch)
            tot = 0.0
            for k in range(0, len(batch), a.micro):
                mb = batch[k:k + a.micro]; L = max(len(x) for x, _ in mb)
                ids = torch.tensor([x + [pad] * (L - len(x)) for x, _ in mb], device="cuda")
                lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in mb], device="cuda")
                att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in mb], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = m(input_ids=ids, attention_mask=att).logits
                lp = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                                       lab[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
                (lp / n_tok).backward(); tot += lp.item()
            torch.nn.utils.clip_grad_norm_([p_ for p_ in m.parameters() if p_.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0 or step == total:
                log.append({"step": step, "epoch": ep, "loss": tot / n_tok, "lr": sched.get_last_lr()[0]})
                print(log[-1], f"{time.time() - t0:.0f}s", flush=True)
    out = Path(a.out); m.config.use_cache = True
    if a.lora:
        m.save_pretrained(out)  # adapter only
    else:
        m.to(torch.bfloat16).save_pretrained(out, safe_serialization=True); tok.save_pretrained(out)
    write_json(out / "tune_config.json", {"args": vars(a), "n_examples": len(ex), "steps": total, "log": log,
                                          "seconds": round(time.time() - t0)})


if __name__ == "__main__":
    main()
