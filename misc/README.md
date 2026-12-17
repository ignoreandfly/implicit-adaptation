# misc: explored, not in the final report

Work we tried during the project that the final report does not use, kept for reference with its
original folder layout (`misc/train/...` was `train/...`, and so on):

- **Forking tokens**: fork-pair data and fork-LoRA training (`train/fork_lora.py`, `train/fork_pairs.py`),
  fork-based decoding (`methods/fork_mbr.py`), fork analyses (`analysis/fork_*`, `analysis/global_forks*`,
  `analysis/first_token_control.py`), their run scripts and results.
- **Self-SSFT** (self-generated forking-token SFT, 1B/7B): `train/ssft_lora.py`, `analysis/ssft_*`,
  `analysis/plot_ssft.py`, `scripts/gcp_ssft.sh`, `results/ssft_self*`, `HANDOFF_SSFT.md`.
- **Sparse extrapolation** of the RL weight change: `analysis/sparse_extrap.py`, `scripts/gcp_sparse.sh`,
  `results/sparse_extrap`.
- **Fork-LoRA robustness / full-data retries**: `scripts/queue_base_robustness.sh`, `scripts/queue_fulldata_retry.sh`.
- **Judge model** for answer selection: `train/judge_lora.py`, `analysis/judge_select.py`, its scripts.
- Planning notes (`ROADMAP.md`, `SCALE_NOTES.md`) and an early Colab notebook.

These files are not wired into the main code any more. To rerun one, move it back to its original folder
(imports such as `from train.fork_pairs import ...` assume the original layout).
