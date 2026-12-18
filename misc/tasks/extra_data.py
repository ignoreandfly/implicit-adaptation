"""SVAMP and ARC-Challenge in the jsonl format of adapters.hewitt_rules ({"question", "answer"}).

  data/gsm8k/svamp.jsonl      SVAMP test (ChilleD/SVAMP, 300 problems), question = body + question
  data/gsm8k/svamp_dev.jsonl  SVAMP train (first 300 of ChilleD/SVAMP train)
  data/arc/test.jsonl         ARC-Challenge test (1,172), question + lettered choices, answer = letter
  data/arc/dev.jsonl          ARC-Challenge validation (299)

    python -m misc.tasks.extra_data
"""
from pathlib import Path

from datasets import load_dataset

from common.io import write_jsonl


def num(x):
    x = float(x)
    return str(int(x)) if x == int(x) else str(x)


def svamp(split, limit=None):
    ds = load_dataset("ChilleD/SVAMP", split=split)
    rows = [{"question": f"{r['Body'].strip()} {r['Question'].strip()}", "answer": num(r["Answer"])} for r in ds]
    return rows[:limit] if limit else rows


def arc(split):
    out = []
    for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split):
        labels = r["choices"]["label"]
        letters = [chr(ord("A") + i) for i in range(len(labels))]  # some items use 1-4: map to A-D
        ch = "\n".join(f"{l}. {t}" for l, t in zip(letters, r["choices"]["text"]))
        out.append({"question": f"{r['question']}\n{ch}", "answer": letters[labels.index(r["answerKey"])]})
    return out


if __name__ == "__main__":
    Path("data/gsm8k").mkdir(parents=True, exist_ok=True); Path("data/arc").mkdir(parents=True, exist_ok=True)
    for name, rows in [("data/gsm8k/svamp.jsonl", svamp("test")), ("data/gsm8k/svamp_dev.jsonl", svamp("train", 300)),
                       ("data/arc/test.jsonl", arc("test")), ("data/arc/dev.jsonl", arc("validation"))]:
        write_jsonl(name, rows)
        print(name, len(rows))
