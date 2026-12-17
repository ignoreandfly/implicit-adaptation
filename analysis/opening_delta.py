"""First-token outcome signal (COMPASS Eq. 7 in token space): for each first response token, share among correct
answers minus share among wrong answers, on a calibration run (heldout500 = GSM8K train[6500:7000]).
    python -m analysis.opening_delta <generations.jsonl> <out.json>
"""
import json, sys
from collections import Counter
from transformers import AutoTokenizer
from common.models import resolve

tok = AutoTokenizer.from_pretrained(resolve("olmo2-1b-base")[0])
R = [json.loads(l) for l in open(sys.argv[1])]
first = lambda r: (tok.encode(r["output"], add_special_tokens=False) or [tok.eos_token_id])[0]
pos = Counter(first(r) for r in R if r["score"]["lenient_correct"]); neg = Counter(first(r) for r in R if not r["score"]["lenient_correct"])
P, N = sum(pos.values()), sum(neg.values())
dp = {t: pos[t] / P - neg[t] / N for t in set(pos) | set(neg)}
json.dump({str(k): v for k, v in dp.items()}, open(sys.argv[2], "w"))
for t, v in sorted(dp.items(), key=lambda kv: kv[1])[:3] + sorted(dp.items(), key=lambda kv: -kv[1])[:3]:
    print(f"{tok.decode([t])!r:10} dp {v:+.3f}  correct {pos[t]} wrong {neg[t]}")
