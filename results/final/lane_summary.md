# GPU 3 overnight lanes (scripts/final_runs.sh), 2026-12-15/16: fixes for the milestone feedback

Source logs: logs/final/laneA.log, logs/final/laneB.log. Many cells failed when the home disk quota ran out
(about 01:50-02:40); those are marked FAIL and were not rerun.

## Lane A: fork-branch training, soft fork weights, seed replicates (GSM8K)

| Check / cell | heldout500 | full test |
|---|---|---|
| Table 2 reproduction check, SFT | 0.698 (Table 2: 0.698) | |
| Table 2 reproduction check, Base | 0.41 (Table 2: 0.41) | |
| SFT soft fork weights (softw_g2), best adapter step 100 | 0.704 | FAIL |
| Base soft fork weights | FAIL (training) | FAIL |
| Fork-branch RFT data, SFT and Base | FAIL (data generation) | FAIL |
| SFT seed 1: RFT, contrast, RFT+contrast, RFT+random | FAIL | FAIL |
| SFT seed 2: RFT | | 0.628 |
| SFT seed 2: contrast, lambda 1 (picked on heldout500: 0.776) | | 0.623 |
| SFT seed 2: RFT + contrast, lambda 1 (heldout500: 0.790) | | 0.639 |
| SFT seed 2: RFT + random, lambda 0.25 (heldout500: 0.762) | | 0.623 |

Lambda sweeps on heldout500, seed 2: contrast 0.722 / 0.734 / 0.776 / 0.774 and RFT+contrast 0.760 / 0.786 / 0.790 / 0.776
for lambda 0.25 / 0.5 / 1 / 2; RFT+random 0.762 / 0.744 / 0.728 / 0.728.

What this answers: comment 1 (Table 2 consistency) - the Base and SFT Table 2 numbers reproduce exactly. Comment 3
(fork-branch training unclear) - the fork-branch runs did not complete, so there is no new result for it; the appendix
can only describe the method. Seed replicates exist for seed 2 only (SFT), so no spread can be reported.

## Lane B: SVAMP baselines, 7B voting

| Model | SVAMP greedy | SVAMP majority of 10 | pass@10 |
|---|---|---|---|
| 1B Base | 0.423 | 0.567 | 0.777 |
| 1B SFT | 0.637 | 0.703 | 0.860 |
| 1B Instruct | 0.683 | 0.743 | 0.873 |

Older plain-prompt setting, not the report's chat-template setting. 7B SFT / Instruct greedy and voting: FAIL (quota).
