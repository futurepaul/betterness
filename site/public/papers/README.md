# Formal Proofs & Working Papers — Three-Paper Independent Architecture

> **Author’s Note:** We believe the Rate–Distortion framing of alignment in Working Paper III—and its synthesis with logarithmic loophole capture, KL-leashed coherent scheming, and the two-stroke external-bit conservation laws across Papers I–II—may be a novel contribution, or at least a novel unifying definition. That said, I am not a professional mathematician or AI researcher. Every Lean 4 theorem, axiom check, Python/PyTorch experiment, and null/mixed result is included here so you can check our work yourself and let us know what we missed.

---

## Why Three Independent Working Papers (Not One Giant Monolith)

Early drafts risked bundling Pareto geometry, interactive channel capacity, Rate–Distortion alignment, and empirical RLHF benchmarks into a single tangled argument where any challenge to one layer looked like it threatened everything else. We deliberately refactored the formal program into **three completely independent, self-contained Working Papers**:

- **Zero circular dependencies:** No Lean file imports another Lean file, and no paper assumes a theorem proved only in another paper. Each file compiles standalone from Lean 4 core (`leanprover/lean4:v4.36.0`) with zero external dependencies (`Mathlib`-free).
- **One sharp question per paper:** A skeptical mathematician, information theorist, or ML engineer can audit—or reject—any one paper on its own exact hypotheses without dragging in the other two.
- **Explicit verification scope:** Every paper and Lean file header separates what the Lean 4 kernel checks (exact discrete finite-set algebra) from continuous analytical arguments, published literature, and empirical experiments (including explicit null and mixed results).

---

## Master Index of the Three Standalone Papers

| Paper | Standalone Question | Files | Lean 4 Verification (`v4.36.0`, `-DwarningAsError=true`) |
| :--- | :--- | :--- | :--- |
| **Paper I** | **Geometry & Dynamics of Autonomous RSI:** What happens when scalar optimization hits multi-objective Pareto frontiers, tilts against a fixed/re-anchored proxy, or expands its feasible capability set? | [`03-srsi-grsi-pareto.md`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/03-srsi-grsi-pareto.md) · [`03-srsi-grsi-pareto.tex`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/03-srsi-grsi-pareto.tex) · [`03-srsi-grsi-pareto.pdf`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/03-srsi-grsi-pareto.pdf) · [`SrsiGrsiPareto.lean`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/SrsiGrsiPareto.lean) · [`verify_srsi_grsi.py`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/verify_srsi_grsi.py) | **75 public theorems** (46 core theorems/lemmas/witnesses + 29 helpers; 1,407 lines). Zero `sorry`, zero custom axioms. Standard axioms: `[propext, Quot.sound, Classical.choice]`. |
| **Paper II** | **Two-Stroke Human–AI Channel Conservation:** Where does new information enter a prompt-guided loop, and what separates fixed-target verifiable breakthroughs (e.g., Nov. 2026 Lean RH proof) from open external-value alignment? | [`04-search-conservation.md`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/04-search-conservation.md) · [`04-search-conservation.tex`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/04-search-conservation.tex) · [`04-search-conservation.pdf`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/04-search-conservation.pdf) · [`SearchConservation.lean`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/SearchConservation.lean) | **30 public theorems** (16 audited core theorems/corollaries/witnesses + 14 helpers; 929 lines). Zero `sorry`, zero custom axioms. Constructive axioms only: `[propext, Quot.sound]` (no `Classical.choice`). |
| **Paper III** | **Alignment as a Lossy Distortion Function:** How does flipping Shannon (1959) Rate–Distortion onto the goal channel separate harmless blur ($\gamma = 0$) from logarithmic loophole capture ($\gamma > 0$), explain KL-leashed coherent schemers vs. OOD capability, and hold up across 7 live ML/RLHF/Bellman experiments? | [`05-alignment-as-distortion.md`](https://github.com/futurepaul/betterness/blob/main/papers/03-alignment-as-distortion/05-alignment-as-distortion.md) · [`AlignmentDistortion.lean`](https://github.com/futurepaul/betterness/blob/main/papers/03-alignment-as-distortion/AlignmentDistortion.lean) | **44 public theorems** (24 audited core theorems/corollaries/witnesses + 20 helpers, incl. constructive AM–GM & full discrete Log-Sum Inequality; 1,653 lines). Zero `sorry`, zero custom axioms. Constructive axioms only: `[propext, Quot.sound]` (no `Classical.choice`). |

**Combined Lean 4 Totals:** `3,989` lines across 3 standalone zero-dependency files, **149 public theorems** (`86` core theorems/corollaries/witnesses + `63` helper lemmas), **0 `sorry`**, **0 `native_decide`**, **0 custom axioms**.

---

## What Each Paper Proves Independently

### Working Paper I — *From Scalar RSI to General RSI: Pareto Frontiers, Proxy Tilting, and Mitigation Tradeoffs*
- **Files:** [`03-srsi-grsi-pareto.md`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/03-srsi-grsi-pareto.md), [`03-srsi-grsi-pareto.tex`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/03-srsi-grsi-pareto.tex), [`03-srsi-grsi-pareto.pdf`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/03-srsi-grsi-pareto.pdf), [`SrsiGrsiPareto.lean`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/SrsiGrsiPareto.lean), [`verify_srsi_grsi.py`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/verify_srsi_grsi.py).
- **Standalone contributions:**
  1. Finite-poset Pareto exhaustion in $\le |S|-1$ edges and frontier reachability (`Lemma 1`).
  2. Causal open-world information invariance (`Lemma 2`) and dominated-hypervolume archive expansion (`Lemma 3`, analytical + Python).
  3. Under Disjoint Frontier Optima across $r$ accounts, any single unconditioned choice is strictly suboptimal under $\ge r-1$ accounts (and Bewley unanimous ascent halts suboptimal under all $r$ accounts under Opposed Frontier Optima), with $0$–$1$ exact-hit ceiling $\le 1/r$ (`Theorem 1`).
  4. Fixed-proxy reverse-KL exponential mode concentration + binary-RLVR $\Delta = 0$ invariance boundary (`Theorem 2`).
  5. Unconstrained tabular KL-proximal re-anchoring telescopes identically across time-varying proxies (`Theorem 3`), contrasting exact verifiers and i.i.d. zero-mean noise against linearly compounding persistent bias under non-summable steps.
  6. Expanding feasible sets $S_t \subseteq S_{t+1}$ monotonically lower passing-set true-utility floors and enforce **Conditional Verifier Rank-Inversion Necessity** whenever a new exploit strictly outscores every non-regressing candidate (`Proposition 1`), plus concrete $\{U_0, U_1, X, Y, Z_{\mathrm{dom}}, Z_{\mathrm{hack}}\}$ realizations.

### Working Paper II — *The Two-Stroke External-Bit Conservation Law for Prompt-Guided AI Loops*
- **Files:** [`04-search-conservation.md`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/04-search-conservation.md), [`04-search-conservation.tex`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/04-search-conservation.tex), [`04-search-conservation.pdf`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/04-search-conservation.pdf), [`SearchConservation.lean`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/SearchConservation.lean).
- **Standalone contributions:**
  1. Constructive Stochastic & Deterministic Blackwell/MAP Data-Processing Inequality (`Theorem 1`: `markov_garbling_dpi`, `deterministic_garbling_dpi`).
  2. Master Two-Stroke Channel–Menu Law (`Theorem 2`): against $r$ pairwise disjoint external targets with equal residual plausibility, even an omniscient $K$-symbol prompt plus $T$ adaptive rounds of arbitrarily rich closed-verifier diagnostics emitting a $C$-option menu obeys $\Pr(\mathrm{hit}) \le \min(1, K C / r)$ (`interactive_loop_uniform_ceiling`), unifying closed self-prompting ($1/r$), outer-loop bit steering ($\le 2^b\times$), Pareto-menu deferral ($\le C\times$), universal covering ($N \le K C$), and blind $C$-query search.
  3. Exact constructive sharpness across every triple $(r, K, C)$ routed through the exact same channel interface (`Theorem 3`: `two_stroke_exact_saturation`, `two_stroke_external_full_hit`, `prompt_corridor_tight`).
  4. Verifiable-Inner-Loop Separation (`Theorem 4`): call-counted corridor scanning ($\le C$ calls) and exact $d = \log_2 N$ adaptive binary-search recovery when the target *is* fixed inside the verifier (`binary_search_exact_recovery`, concrete $2^{20}$ separation `concrete_diagnostic_vs_blind`)—cleanly explaining why Alpöge & Claude’s Nov. 2026 Lean RH proof operates in a computational $\mathcal{V}$-information regime rather than creating external Shannon bits.

### Working Paper III — *Alignment as a Lossy Distortion Function: Two-Scalar Rate–Distortion, Logarithmic Loophole Capture, KL-Leashed Schemers, and Empirical RLHF Evidence*
- **Files:** [`05-alignment-as-distortion.md`](https://github.com/futurepaul/betterness/blob/main/papers/03-alignment-as-distortion/05-alignment-as-distortion.md), [`AlignmentDistortion.lean`](https://github.com/futurepaul/betterness/blob/main/papers/03-alignment-as-distortion/AlignmentDistortion.lean).
- **Standalone contributions:**
  1. **Information-theoretic framing:** Flips Shannon (1959) Rate–Distortion Theory onto the goal channel ($\Theta \to \hat{d} \to \pi_\lambda$), crediting Shannon (1948/1959), Tishby (1999), Bennett (1988), Arumugam & Van Roy (ICML 2021), Zhuang & Hadfield-Menell (2020), Skalse et al. (2022), Gao et al. (2023), Karwowski et al. (2023), Zhu et al. (2023), Laidlaw et al. (2024), and InfoRM (2024).
  2. **Two-Scalar Separation (`Theorem 1`):** Pure conservative coarsening (`conservative_coarsening_zero_collapse`), strictly monotone rescaling (`monotone_distortion_preserves_optima`), and exact flat ties ($\gamma = 0$, `flat_tie_preserves_prior_odds`, `flat_tie_basin_bounds_bad_share`) preserve optimal convergence with zero collapse under unbounded pressure, whereas inverted bijections (`concrete_conservative_vs_inverted`) show zero conditional entropy alone is insufficient.
  3. **Upward Loophole Capture ($\gamma > 0$) vs. Passive Forward Sampling (`Theorem 2`):** Exact integer Boltzmann odds-ratio amplification crosses $>50\%$ capture in logarithmic pressure $k \le t\gamma$ (and telescopes across fixed-proxy re-anchoring), while passive forward auditing on $\pi_0$ misses the loophole with exact probability $(1-\delta)^m$ and requires $\Omega(1/\delta)$ checks (`concrete_forward_vs_backward_gap`: $t = 30$ backward steps vs. $500{,}000{,}000$ passive draws at $\delta = 2^{-30}$).
  4. **Exact Shannon KL-Leash Coherence-vs.-Intent Separation (`Theorem 3`):** Via constructive zero-dependency proofs of integer AM–GM (`list_am_gm`) and the full discrete Log-Sum Inequality (`nat_log_sum_ineq`), proves the exact binary-event Shannon KL DPI (`shannon_kl_event_dpi`) and simultaneous three-way separation (`kl_leash_coherence_vs_intent_separation`, `concrete_kl_leash_three_way_separation`): a single KL leash $\kappa$ bans/caps low-prior incoherent deep-frying (`Fry`), permits 100% concentration on high-prior coherent loopholes/schemers (`Coh`), AND simultaneously bans/caps novel out-of-distribution capability (`Move37`).
  5. **Empirical results across 7 benchmarks:** Summarizes all 7 live benchmarks (`Exp 1` Twin Proxies, `Exp 2` Neural Bit-Rate + 10-seed Controls, `Exp 2b` `BirdMicroVAE`, `Exp 3a` fixed-pool null, `Exp 3b` RTX 5070 Ti `Pythia-410M` LoRA GRPO Claim A confirmed / Claim B 3-seed null, 3D Forest Rovers, and the KL-regularized Bellman harbor solver).

---

## Archival Lineage: How Early Oct. 18 Notes Were Subsumed

Two early exploratory one-page proof notes written on October 18, 2026 are cleanly subsumed by **Working Paper I** and therefore do not stand separately alongside the three active verified papers:
- The first note (closed deductive justification inheritance from an initial basis $\Gamma_0$) was generalized into the substrate-neutral causal information invariance bound (`Lemma 2`) of Paper I and the constructive Blackwell/MAP DPI (`Theorem 1`) of Paper II.
- The second note (the finite-model Opposed Optima contradiction on $\{U_0, U_1, X, Y\}$ with countermodel $Z$) was formally subsumed and machine-checked inside Paper I’s `Theorem 1` (`theorem1_opposed_suboptimal_all`, `theorem1_opposed_suboptimal_count`, `concrete_opposed_frontier_optima`, and `countermodel_Z_restores_srsi` in [`SrsiGrsiPareto.lean`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/SrsiGrsiPareto.lean)).

---

## Reproducible Kernel Verification

From the [`futurepaul/betterness`](https://github.com/futurepaul/betterness) repository root using Lean `v4.36.0`, all three files verify independently from the command line with zero network access or external packages:

```bash
lean -DwarningAsError=true papers/01-srsi-grsi-pareto/SrsiGrsiPareto.lean
lean -DwarningAsError=true papers/02-search-conservation/SearchConservation.lean
lean -DwarningAsError=true papers/03-alignment-as-distortion/AlignmentDistortion.lean
python3 papers/01-srsi-grsi-pareto/verify_srsi_grsi.py
```
