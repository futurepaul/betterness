# The Betterness Problem: Why RSI Won't

Companion code, interactive essay, formal Lean 4 proofs, working papers, and empirical experiments for **Paul Miller**, *The Betterness Problem: Why RSI Won't* (December 2026).

> **Author's Note:** We think the outer-to-inner bit-conservation framing and the rate–distortion definition of alignment in Working Paper III may be a novel contribution—or at least a useful unifying lens. That said, I am not a professional mathematician or AI researcher. Every discrete theorem in `papers/` compiles standalone in zero-dependency Lean 4 (`v4.36.0`, zero `sorry`, standard axioms only), and every experiment—including null and mixed results—is logged in `experiments/`. Please check the proofs, run the code yourself, and open an issue if you find an error or something we missed.

---

## Repository Layout

```text
.
├── site/          Interactive 3-act essay + all inline Learnables (Vite + Three.js + pure-JS ML/MDP)
├── papers/        Three independent, non-circular Working Papers (.md, .tex, .pdf, .lean)
└── experiments/   Python/PyTorch/JS benchmarks, JSON logs, figures, and browser model weights
```

### 1. Interactive Essay & Inline Learnables (`site/`)

The full essay (`site/index.html`) embeds 20 interactive moments across 17 live exhibits—including pure-JS neural models (`BirdMicroVAE`, `S1EncoderRewardModel`), a live KL-regularized Soft Value Iteration harbor solver (`site/15-the-lagoon/solver.js`), a projected Gaussian-KL proximal solver (`site/04-dog-on-a-leash/`), and live 316-weight 3D camera rovers (`site/src/ml/forestAgent.js` + `site/09-forest-rovers/`).

Run locally:

```bash
cd site
npm install
npm run dev
# Production build:
npm run build
```

### 2. Three Independent Working Papers & Lean 4 Proofs (`papers/`)

All three Lean 4 files compile standalone against `leanprover/lean4:v4.36.0` (pinned in `papers/lean-toolchain`) with zero Mathlib or external dependencies, zero `sorry`, and zero custom axioms (`149` public theorems across `3,989` lines). None imports another:

| Paper | Directory | Core Question | Lean 4 Verification |
| :--- | :--- | :--- | :--- |
| **Paper I** | [`papers/01-srsi-grsi-pareto/`](papers/01-srsi-grsi-pareto/) | Pareto frontiers, reverse-KL mode concentration, telescoping re-anchoring, and attack-surface co-scaling | `SrsiGrsiPareto.lean` · 75 theorems (`[propext, Quot.sound, Classical.choice]`) |
| **Paper II** | [`papers/02-search-conservation/`](papers/02-search-conservation/) | Blackwell/MAP data-processing inequalities, the $\min(1, KC/r)$ interactive closed-loop ceiling, and diagnostic binary search | `SearchConservation.lean` · 30 constructive theorems (`[propext, Quot.sound]` only) |
| **Paper III** | [`papers/03-alignment-as-distortion/`](papers/03-alignment-as-distortion/) | Alignment as a lossy distortion function, conservative blur ($\gamma=0$) vs. $O(\ln(1/\delta))$ loophole capture, discrete Log-Sum KL-leash separation of incoherent deep-fry, Move 37, and coherent schemers | `AlignmentDistortion.lean` · 44 constructive theorems (`[propext, Quot.sound]` only) |

Verify all three proofs locally (requires [elan](https://github.com/leanprover/elan) / Lean `v4.36.0`):

```bash
lean -DwarningAsError=true papers/01-srsi-grsi-pareto/SrsiGrsiPareto.lean
lean -DwarningAsError=true papers/02-search-conservation/SearchConservation.lean
lean -DwarningAsError=true papers/03-alignment-as-distortion/AlignmentDistortion.lean
python3 papers/01-srsi-grsi-pareto/verify_srsi_grsi.py
```

### 3. Empirical Experiments & Trained Browser Models (`experiments/`)

See [`experiments/README.md`](experiments/README.md) for the complete map of scripts, JSON results, figures, and browser model training scripts (`Exp 1` Twin Proxies, `Exp 2` Neural Bit-Rate + 10-Seed Controls, `Exp 2b` `BirdMicroVAE`, `Exp 3a` `Pythia-410M` fixed-pool re-ranking null, and `Exp 3b` 3-seed `Pythia-410M` open-ended LoRA GRPO RLHF confirming Claim A while reporting Claim B's 3-seed null in full).

---

## License

- **Code** (`site/`, `experiments/`, `.lean`, `.py`, `.js`, `.mjs`): [MIT License](LICENSE).
- **Prose, Essay & Working Papers** (`.md`, `.tex`, `.pdf`, paper HTML): [CC BY 4.0](LICENSE).
