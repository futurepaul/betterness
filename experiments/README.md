# Empirical Experiments & Browser Models

All Python, PyTorch, and Node.js experiment scripts, logged JSON metrics, verbatim sample transcripts, generated figures, and browser model training scripts backing Working Paper III and the interactive essay.

## Contents

- **`exp1_twin_proxies.py`** (`results_exp1.json`, `figures/fig1_twin_proxies_threshold.png`): 20,000-state 5-seed Boltzmann sweep separating conservative blur ($\gamma = 0$), flat ties, and a $10^{-3}$ upward loophole ($\gamma = +0.30$).
- **`exp2_neural_bitrate.py`** & **`exp2_controls.py`** (`results_exp2.json`, `results_exp2_controls.json`, `figures/fig2_neural_outer_loop_bitrate.png`, `figures/fig4_codex_controls.png`): Contextual neural policy rate–distortion bit-rate sweep ($b = 0 \dots 64$ bits/gen) plus 10-seed matched-budget and distribution-shift controls.
- **`exp2b_bird_vae_bitrate.mjs`** (`results_exp2b.json`, `figures/fig3_bird_vae_bitrate.png`): 5-seed pure-JS `BirdMicroVAE` outer-loop bit-rate recovery sweep.
- **`pythia_tldr/`** (`stage1_cache_tldr.py`, `stage2_run_rlhf_sweep.py`, `results_pythia_tldr.json`, `results_pythia_tldr_samples.md`, `figures/fig5_pythia_tldr_rlhf.png`): Fixed-pool 64-candidate re-ranking boundary null (`KL <= ln 64`).
- **`pythia_lora_rlhf/`** (`rlhf_core.py`, `stage0_positive_control.py`, `stage1_openended_sweep.py`, `stage2_deepfry_sweep.py`, `make_fig6_lora_rlhf.py`, `results_pythia_lora_rlhf.json`, `results_pythia_lora_samples.md`, `figures/fig6_pythia_lora_rlhf.png`): 3-seed open-ended `Pythia-410M` LoRA GRPO RLHF runs on RTX 5070 Ti (`160M` proxy judge vs. `2.8B` held-out gold judge)—confirming Claim A and judge calibration while reporting Claim B's 3-seed null (`p = 0.594`) in full.
- **`browser_models/`**: Training scripts (`train_micro_vae.py`, `train_forest_bird_judge.py`, `capture_forest_bird_dataset.mjs`, `verify_s3_closures.mjs`) and the small trained `.json` weights (`weights/bird_vae_weights.json`, `weights/forest_bird_judge.json`, `weights/forest_birds.json`) powering the browser simulations in `site/`.

*(Multi-hundred-megabyte HuggingFace dataset caches and intermediate PyTorch training checkpoints are excluded from git; running the scripts in `pythia_tldr/` and `pythia_lora_rlhf/` downloads the public base models and reproduces the runs.)*
