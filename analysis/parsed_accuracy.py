"""Parsed-accuracy breakdown: accuracy, share of outputs with no parseable answer, and accuracy among parsed outputs,
for Base, rules, response / instruction tuning and SFT on the three test sets. Separates format fixes from capability.
    python -m analysis.parsed_accuracy  ->  results/parsed_accuracy.tsv
"""
import json, os

H = "results/hewitt"; RT = "results/response_tuning_test"
SETS = ["gsm8k_test", "gsm8k_svamp", "arc_test"]
GEN = "ans_pen-2_astop_post5_astop_pre-10_div1.5_tok_down-4_tok_up1"  # frozen general rule set
I = "results/hewitt/instruct_test"
ROWS = {
    "1b": [("Base", f"{H}/frozen_1b/{{d}}/base/none"),
           ("Base + rules", f"{H}/general2/1b/test_{{d}}/{GEN}"),
           ("Response tuning (full)", f"{RT}/1b_full/response/{{d}}/none"),
           ("Instruction tuning (full)", f"{RT}/1b_full/instruction/{{d}}/none"),
           ("Response tuning (LoRA)", f"{RT}/1b_lora/response/{{d}}/none"),
           ("Instruction tuning (LoRA)", f"{RT}/1b_lora/instruction/{{d}}/none"),
           ("SFT", f"{H}/frozen_1b/{{d}}/sft/none"),
           ("Instruct", f"{I}/1b/{{d}}/none"),
           ("Instruct + rules", f"{I}/1b/{{d}}/{GEN}")],
    "7b": [("Base", f"{H}/frozen_7b/{{d}}/base/none"),
           ("Base + rules", f"{H}/general2/7b/test_{{d}}/{GEN}"),
           ("Response tuning (LoRA)", f"{RT}/7b_lora/response/{{d}}/none"),
           ("Instruction tuning (LoRA)", f"{RT}/7b_lora/instruction/{{d}}/none"),
           ("SFT", f"{H}/frozen_7b/{{d}}/sft/none"),
           ("Instruct", f"{I}/7b/{{d}}/none")],
}


def load(path):
    return [json.loads(l) for l in open(path + ".generations.jsonl")]


def stats(path):
    R = load(path)
    parsed = [r for r in R if r["score"]["lenient_answer"] not in (None, "")]
    acc = sum(r["score"]["lenient_correct"] for r in R) / len(R)
    pacc = sum(r["score"]["lenient_correct"] for r in parsed) / max(1, len(parsed))
    return acc, 1 - len(parsed) / len(R), pacc


def main():
    out = ["model\tmethod\t" + "\t".join(f"{d}_acc\t{d}_noparse\t{d}_acc_parsed" for d in SETS)]
    for size, rows in ROWS.items():
        for name, pat in rows:
            cells = []
            for d in SETS:
                p = pat.format(d=d)
                cells += [f"{x:.3f}" for x in stats(p)] if os.path.exists(p + ".generations.jsonl") else ["", "", ""]
            out.append(f"{size}\t{name}\t" + "\t".join(cells))
    open("results/parsed_accuracy.tsv", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
