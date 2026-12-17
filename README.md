# Implicit Adaptation for Reasoning: How Much of Post-Training Can a Base Model Recover Without Training?

COMS 4705 final project. Siddhant Bharadwaj and Tanmay Gupta (TA mentor: Rohun Agrawal).
The report is [COMS4705_FInal_Template.tex](COMS4705_FInal_Template.tex).

Post-training (SFT, preference tuning, then RL) makes language models much better at reasoning, but it
needs many sampled solutions and a reward. Base models often already contain the answer: OLMo 2 1B Base
solves 17.4% of GSM8K problems greedily, yet at least one of 64 samples is correct on 85.2%. We ask how much
of the post-training gain can be recovered **in a single greedy pass, without RL**, using deliberately weak
forms of adaptation (following Hewitt et al., *Instruction Following without Instruction Tuning*):

1. **A rule adapter**: three hand-written rules that change next-token scores at decoding time. No training.
2. **Response tuning**: fine-tuning on worked answers with the question removed.

We test both on OLMo 2 Base at 1B and 7B, on GSM8K, SVAMP and ARC-Challenge.

## Main findings

- One frozen rule set, **G**, chosen once on dev data, improves every Base model on every dataset. It closes
  **a quarter (1B) and a third (7B)** of the GSM8K gap to the fully post-trained Instruct model, more than a
  learned activation-steering baseline (COMPASS).
- **Response tuning matches instruction tuning** at 1B (36.5% vs 35.9% on GSM8K), even though the model never
  sees a question during training.
- The recovered gain is mostly **behaviour**: reasoning before answering, stating an answer, then stopping.
- What remains is **selection**: where Base departs from a correct solution, it often ranks the correct number
  second, and fixed rules cannot choose it. That needs training or many samples.

```mermaid
flowchart LR
    subgraph PT["OLMo 2 post-training (released checkpoints)"]
        direction LR
        B["Base"] -->|SFT| S["SFT"] -->|DPO| D["DPO"] -->|RLVR| I["Instruct"]
    end
    B -.->|"rules G<br/>(no training)"| BR["Base + rules"]
    B -.->|"response / instruction tuning<br/>(1,000 GSM8K solutions)"| BT["Base + tuning"]
    B -.->|"COMPASS steering<br/>(learned baseline)"| BC["Base + COMPASS"]
    BR & BT & BC -->|"compare: share of the<br/>Base → Instruct gap closed"| I
```

## Background in one picture

```mermaid
flowchart TB
    Q["GSM8K problem"] --> G1["Greedy, 1 pass<br/>1B Base: 17.4%"]
    Q --> K["64 samples"]
    K --> P["at least one correct<br/>1B Base: 85.2%"]
    K --> M["majority vote<br/>1B Base: 38.0%"]
    P --> A{"The answer is often already<br/>in the base model. Can one greedy<br/>pass reach it without RL?"}
```

Our milestone also found that RL changes few of the model's choices: going from the DPO model to Instruct, the
top token changes at only 4.4% of positions, and at 79.7% of those Instruct picks DPO's second choice.

## Method

### The rule adapter

The Base model stays frozen. At every step we decode greedily from the model's log-probabilities plus a fixed
score `r` from the rules:

```
s(w) = log p_Base(w | x, y<t) + r(w, y<t)
```

```mermaid
flowchart TD
    X["prompt x + response so far y<t"] --> LM["frozen Base model"]
    LM --> LP["log p(w) for every token w"]
    LP --> ADD(("+"))
    R["rules r(w, y<t)"] --> ADD
    ADD --> AM["argmax: next token"]
    AM -->|"append, repeat"| X
    AM -->|"EOS"| OUT["response"]

    subgraph R1["the three rules in G"]
        T["Token shifts<br/>−2 on 'answer' · −4 on '<', '|', 'N'<br/>+1 on newline, Step, First, So"]
        ST["Answer-tied stopping<br/>EOS −10 until 'answer is' is written,<br/>+5 at the end of that sentence"]
        DV["Diversity penalty<br/>−1.5 on every token already used"]
    end
    R1 --> R
```

Each rule targets a failure seen in Base outputs on dev problems:

| Rule | Base failure it fixes | Hewitt et al. version |
|---|---|---|
| Token shifts | answers before reasoning, leaks chat tags like `<\|user\|>`, copies the placeholder "N" | same form (−4 on unwanted tokens, +1 on structure) |
| Answer-tied stopping | stops before answering, or never stops | EOS score that rises with length; replaced because a length tuned at 1B cuts off 7B reasoning |
| Diversity penalty | loops | same (−1.5) |

Figure 1 of the report shows the rules on one test problem: Base answers "The answer is: 8" at once (wrong);
with the rules it writes "8/4 = 2 inches per year ... 2 * 13 = 26" and stops right after the answer (correct).

### How G was chosen (no test data)

```mermaid
flowchart LR
    A["Design each rule alone<br/>on 1B GSM8K dev"] --> B["Combine rules<br/>on 1B GSM8K dev"]
    B --> C["4 candidate rule sets"]
    C --> D["Score on dev sets of<br/>GSM8K, SVAMP, ARC<br/>at 1B and 7B"]
    D --> E["Pick highest mean<br/>dev accuracy = G"]
    E --> F["Freeze G; run once on<br/>every model and test set"]
    L["Length-based stopping fails<br/>on 7B GSM8K dev"] -.->|"answer-tied stopping<br/>added as a candidate"| C
```

### Response tuning and baselines

- **Instruction tuning** fine-tunes Base on 1,000 worked GSM8K solutions after their question. **Response
  tuning** uses the same answers after an empty user turn, so it can only teach what a good solution looks
  like, not how to map a question to it. 1B: all parameters (AdamW, lr 3e-6, batch 64, cosine, 10% warmup,
  epochs chosen on dev from {5, 7, 10, 15, 20}). 7B: LoRA (rank 32, lr 1e-4, 5 or 10 epochs).
- **COMPASS** (learned steering, our baseline): fits per-head activation directions from 800 correct and 800
  incorrect Base responses, steers 8 heads, layer band and strength chosen on 300 further training problems.
  Like the rules, it keeps the weights frozen and costs one greedy pass.
- **Majority vote** over 64 samples: more inference compute instead of rules.
- **References**: the released OLMo 2 SFT and Instruct (SFT, then DPO, then RLVR) models, same prompt.

## Setup

| | |
|---|---|
| Models | OLMo 2 1B and 7B: Base, SFT, DPO, Instruct (same tokenizer and chat format) |
| GSM8K | 1,319 test problems; dev = 200 training problems |
| SVAMP | 300 test problems; dev = 300 training problems |
| ARC-Challenge | 1,172 test questions; dev = the 299 validation questions |
| Prompt | OLMo 2 chat template + "Solve the problem step by step. End your response with 'The answer is N.' where N is the final number." |
| Decoding | greedy, at most 400 new tokens |
| Scoring | GSM8K / SVAMP: first number after "answer is" (or "####", "Answer:"), else the last number. ARC: letter after "answer is". No answer counts as wrong. |

## Results

### Table 1: test accuracy (%)

| Method | 1B GSM8K | 1B SVAMP | 1B ARC | 7B GSM8K | 7B SVAMP | 7B ARC |
|---|---|---|---|---|---|---|
| *No training* | | | | | | |
| Base | 17.4 | 27.0 | 17.7 | 66.9 | 62.7 | 70.6 |
| COMPASS | 20.6 | 27.0 | 14.8 | 71.0 | 67.3 | 70.4 |
| **Base + rules (G)** | **29.5** | **31.7** | **18.1** | **72.0** | **69.3** | **72.0** |
| *Training on 1,000 GSM8K solutions* | | | | | | |
| Response tuning | 36.5 | 41.0 | 13.6 | 65.9 | 59.0 | 66.1 |
| Instruction tuning | 35.9 | 36.7 | 20.6 | 65.7 | 63.0 | 72.3 |
| *Full post-training (reference)* | | | | | | |
| SFT | 59.4 | 61.7 | 32.9 | 75.5 | 81.0 | 78.4 |
| Instruct | 67.9 | 68.3 | 37.8 | 82.9 | 84.3 | 79.0 |
| Instruct + rules (G) | 67.9 | 69.0 | 36.4 | 82.4 | 82.7 | 77.4 |

Bold: best result without training. At 7B, response and instruction tuning use LoRA.

### Share of the Base → Instruct gap closed (%)

Computed from Table 1 as (method − Base) / (Instruct − Base); 0 is Base, 100 is Instruct.

```mermaid
xychart-beta
    title "Share of the Base-to-Instruct gap closed (%)"
    x-axis ["1B GSM8K", "1B SVAMP", "1B ARC", "7B GSM8K", "7B SVAMP", "7B ARC"]
    y-axis "% of gap closed" -15 --> 35
    bar [6, 0, -14, 26, 21, -2]
    bar [24, 11, 2, 32, 31, 17]
```

| | 1B GSM8K | 1B SVAMP | 1B ARC | 7B GSM8K | 7B SVAMP | 7B ARC |
|---|---|---|---|---|---|---|
| COMPASS (first bars) | 6 | 0 | −14 | 26 | 21 | −2 |
| Base + rules G (second bars) | 24 | 11 | 2 | 32 | 31 | 17 |

- At 7B the rules raise GSM8K from 66.9% to 72.0%, closing 32% of the gap to Instruct (82.9%) and 59% of the
  gap to SFT (75.5%). At 1B they add 12.1 points (24% of the gap).
- COMPASS gains 3.2 points on 1B GSM8K and 4.1–4.6 points on the 7B math datasets: less than the rules in
  every case, and nothing on ARC.
- At 7B, neither kind of tuning beats Base, whereas the rules do.
- Rules do not help Instruct (−1.6 to +0.7 points), which already behaves as they would enforce.
- Base + rules stays below SFT in every column, so none of the RL stage's gain (SFT → Instruct: 8.5 points on
  1B GSM8K, 7.4 at 7B) is recovered.

### Rules versus more compute (Table 2; 500 GSM8K test problems)

| Method | Cost | 1B Base | 1B Instruct |
|---|---|---|---|
| Greedy | 1× | 17.4 | 68.0 |
| Greedy + rules (G) | 1× | 29.8 | 68.8 |
| Majority vote, 64 samples | 64× | 38.0 | 77.2 |

On 1B Base, voting gains 20.6 points at 64 times the cost; the rules gain 12.4 points in one pass. On Instruct
the pattern reverses (voting +9.2, rules +0.8).

## Analysis

### The rules fix mostly behaviour (Table 3, GSM8K test)

| Size | Model | Acc. | Answer-first | No stop | Tag leak | Acc. if reasoning |
|---|---|---|---|---|---|---|
| 1B | Base | 17.4 | 37.8 | 14.4 | 9.2 | 25.0 |
| 1B | Base + rules | 29.5 | 6.8 | 2.7 | 4.3 | 31.4 |
| 1B | SFT | 59.4 | 0.0 | 1.4 | 0.0 | 59.4 |
| 7B | Base | 66.9 | 3.3 | 9.7 | 10.8 | 68.5 |
| 7B | Base + rules | 72.0 | 0.2 | 2.8 | 0.2 | 72.1 |
| 7B | SFT | 75.5 | 0.0 | 4.2 | 0.0 | 75.5 |

Answer-first: output begins with "The answer". No stop: output reaches the 400-token limit. Tag leak: output
writes chat-format tags. Acc. if reasoning: accuracy on outputs of at least 15 tokens.

```mermaid
flowchart LR
    G["Post-training gain"] --> BH["Behaviour<br/>reason first · state an answer · stop<br/>no tag leaks, no loops"]
    G --> SL["Selection<br/>pick the right quantity among<br/>candidates Base already ranks highly"]
    BH -->|"recovered by"| RR["rules G (no training)"]
    SL -->|"not recovered by rules;<br/>needs"| TR["training or many samples"]
```

At 1B, most of the gain comes from making the model reason at all: answer-first outputs drop from 37.8% to
6.8%, but accuracy when the model does reason rises only from 25.0% to 31.4% (SFT: 59.4%). At 7B, Base already
reasons, so the rules mainly fix stopping and tag leaks. On ARC, 1B Base answers only 60.5% of questions, and
accuracy on answered ones moves only from 29.3% to 31.7%.

### Ablation: which rules matter (Table 4, GSM8K test)

| Rules | 1B | 7B |
|---|---|---|
| None (Base) | 17.4 | 66.9 |
| All (G) | 29.5 | 72.0 |
| G without token shifts | 18.5 | 70.6 |
| G without answer-tied stopping | 29.6 | 71.7 |
| G without diversity penalty | 28.2 | 71.7 |
| G with length-based stopping instead | 27.5 | 54.0 |

At 1B the token shifts carry the gain. The first rule set stopped after a length tuned at 1B; at 7B this cut off
reasoning and dropped accuracy to 54.0%, far below Base. Tying stopping to the answer sentence fixed it at both
sizes. Exempting digits from the diversity penalty lowered 1B GSM8K dev accuracy (33.0% to 30.5%).

### Where 1B Base still fails

We fed SFT's correct dev solutions through 1B Base token by token (teacher forcing), on the 81 dev problems that
SFT solves and Base + rules does not, and recorded where Base's top choice first differs from SFT's.

```mermaid
flowchart TD
    A["81 dev problems:<br/>SFT right, Base + rules wrong"] --> B["Feed SFT's solution through Base,<br/>token by token"]
    B --> C["First disagreements:<br/>mostly stylistic openings<br/>(rules can change these)"]
    B --> D["Later disagreements:<br/>mostly numbers"]
    D --> E["111 number tokens:<br/>correct number is Base's 2nd choice 58%,<br/>in its top 5 78%"]
    D --> F["Operands: the correct number<br/>is already in the context 92%"]
    E & F --> G["Near-misses in choosing which quantity.<br/>A rule boosting numbers in context<br/>lowered dev accuracy (32.5% → 29.5%)"]
```

A typical case (Figure 4 of the report): *"Two years ago, Jared was twice as old as Tom. If Tom will be 30 in
five years, how old is Jared now?"* (gold 48).

| Model | Output | |
|---|---|---|
| 1B Base | "Jared is 30 − 5 = 25 years old. Jared is 25 + 2 = 27 years old." | 27, wrong |
| 1B Base + rules | "Tom is currently 30 − 5 = 25 years old. So, Jared is twice as old as Tom ... 2 * 25 = 50" | 50, wrong |
| 1B SFT | "... Two years ago, Tom's age was 25 − 2 = 23 ... 2 * 23 = 46 years ..." | 48, correct |

Fed SFT's solution at "... so Jared's age two years ago was __", Base prefers 23 (Tom's age, p = 0.66) over
SFT's 2, the start of 2 * 23 (p = 0.32). The arithmetic is right; the wrong quantity is chosen.

## Conclusion and limits

A single frozen set of three hand-written decoding rules recovers a quarter (1B) to a third (7B) of the GSM8K
gap between Base and Instruct in one greedy pass, and response tuning on 1,000 answers matches instruction
tuning at 1B. The recovered part is behaviour. The rest is selection, which needs training: in our milestone,
training SFT on its own correct and incorrect solutions closed about 60% of the SFT-to-Instruct gap on GSM8K
(58.2% to 64.1%; Instruct 68.1%).

Limits: one model family, three datasets, two sizes; Base gets the chat template and we do not study prompting;
the rules are hand-written and model-specific; at 7B the tuning uses LoRA; the token-level analysis covers 1B
dev problems only.

Future work: add the missing selection cheaply, for example by training only where Base ranks the correct token
second; and tool use, since a calculator could fix the arithmetic slips that remain (a preliminary run suggests
a small gain: +1.3 points on 1B GSM8K (p = 0.012) and +1.1 at 7B (p = 0.038) over G, paired McNemar; code in
[adapters/calculator.py](adapters/calculator.py), numbers in [results/calc/summary.tsv](results/calc/summary.tsv)).

## Repository

```mermaid
flowchart LR
    subgraph data["data (gitignored)"]
        T1["tasks/gsm8k.py<br/>GSM8K splits"]
        T2["tasks/extra_data.py<br/>SVAMP, ARC"]
    end
    subgraph core["methods"]
        RU["adapters/hewitt_rules.py<br/>rule adapter G (+ calc option)"]
        CO["adapters/compass.py<br/>COMPASS baseline"]
        RT["train/response_tune.py<br/>response / instruction tuning"]
    end
    subgraph an["analysis and figures"]
        A1["fig_method.py · fig_passk.py"]
        A2["behaviour_table.py · inference_cost_table.py"]
        A3["divergence.py · rl_delta.py"]
    end
    data --> core --> R["results/"] --> an
```

```
adapters/    rule adapter G (hewitt_rules.py), calculator rule, COMPASS
analysis/    tables, figures, divergence / RL-delta analyses, milestone Table 2 tests
common/      model registry (models.py), prompts, jsonl I/O
evaluation/  generation (HF / vLLM) and metrics
methods/     inference-time methods used in the milestone (greedy, sampling, contrastive, DoLa, CFG, ...)
tasks/       dataset loaders and answer checking
train/       response tuning, RFT / ReasonMaxxer / contrastive LoRA (milestone)
scripts/     run scripts for every experiment
results/     metrics for every run (generations are gitignored)
misc/        explored work not in the report (forking tokens, Self-SSFT, sparse extrapolation, judge),
             and the full experiment log (misc/EXPERIMENT_LOG.md)
```

### Reproducing the report

| Report item | Script |
|---|---|
| Rule design and choice of G, test runs (Table 1 rules rows) | `scripts/hewitt_dev.sh`, `scripts/hewitt_general2.sh` |
| Base and SFT references | `scripts/hewitt_frozen_1b.sh`, `scripts/hewitt_frozen_7b.sh`, `scripts/hewitt_sft_ref.sh` |
| Instruct and Instruct + rules | `scripts/hewitt_instruct_test.sh`, `scripts/instruct7b_rules.sh` |
| COMPASS | `scripts/compass_1b.sh`, `scripts/compass_7b.sh` |
| Response / instruction tuning | `scripts/response_tuning.sh`, `scripts/response_tuning_lora.sh`, `scripts/response_tuning_test.sh` |
| Table 2 and Figure 2 (64 samples) | `scripts/passk_final.sh`, `analysis/inference_cost_table.py`, `analysis/fig_passk.py` |
| Table 3 (behaviour vs skill) | `analysis/behaviour_table.py` |
| Table 4 (ablation) | `scripts/hewitt_ablation.sh` |
| Where Base fails (Figure 4) | `analysis/divergence.py` |
| Figure 1 | `analysis/fig_method.py` |
| Calculator (future work) | `scripts/calc_runs.sh` |

Single run of the rule adapter:

```bash
python -m tasks.gsm8k --out data/gsm8k
python -m adapters.hewitt_rules --model olmo2-1b-base --task gsm8k --split test \
    --grid '[{"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1}]' \
    --out results/hewitt/example
```

Environments (torch 2.7.1, transformers 4.57.1, peft 0.17.0; vLLM 0.9.2 in a separate env for sampling) and
GPU notes are in [RUNBOOK.md](RUNBOOK.md).
