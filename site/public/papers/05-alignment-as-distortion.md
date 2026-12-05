---
type: working-paper
paper: III
title: "Alignment as a Lossy Distortion Function: Two-Scalar Rate–Distortion, Logarithmic Loophole Capture, KL-Leashed Schemers, and Empirical RLHF Evidence"
summary: Standalone Working Paper III companion to AlignmentDistortion.lean (pinned Lean v4.36.0, 24 audited public theorems/witnesses, constructive axioms [propext, Quot.sound] only) and all 7 live empirical experiments (Exp 1 Twin Proxies, Exp 2 Neural Bit-Rate + 10-seed Controls, Exp 2b BirdMicroVAE, Exp 3a Pythia-410M fixed-pool null, Exp 3b RTX 5070 Ti Pythia-410M LoRA GRPO Claim A confirmed / Claim B 3-seed null, 3D Forest Rovers, and KL-regularized Bellman harbor solver).
tags: [proof, working-paper, alignment, rate-distortion, shannon-1959, loophole, kl-leash, schemers, rlhf, lean4, empirical]
created: 2026-12-05
updated: 2026-12-05
---

# Alignment as a Lossy Distortion Function: Two-Scalar Rate–Distortion, Logarithmic Loophole Capture, KL-Leashed Schemers, and Empirical RLHF Evidence

*Working Paper III in our three-paper independent series (see [`README.md`](https://github.com/futurepaul/betterness/blob/main/papers/README.md)). Standalone companion to [`AlignmentDistortion.lean`](https://github.com/futurepaul/betterness/blob/main/papers/03-alignment-as-distortion/AlignmentDistortion.lean) (pinned to `leanprover/lean4:v4.36.0`) and the reproducible empirical suites in [`experiments/`](https://github.com/futurepaul/betterness/tree/main/experiments).*

> **Author’s Note:** We believe this Rate–Distortion framing of alignment and its synthesis with logarithmic loophole capture and KL-leashed coherent scheming may be a novel contribution—or at least a novel unifying definition. That said, I am not a professional mathematician or AI researcher. Every Lean 4 theorem, Python/PyTorch experiment, and null/mixed result is included here so you can check our work yourself and let us know what we missed.

---

## 1. Scope, Independence, and Core Thesis

**Independence statement:** This working paper is completely self-contained. Every discrete theorem stated in Sections 3–5 is proved from scratch inside [`AlignmentDistortion.lean`](https://github.com/futurepaul/betterness/blob/main/papers/03-alignment-as-distortion/AlignmentDistortion.lean) with zero external imports and zero dependency on Working Paper I ([`03-srsi-grsi-pareto.md`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/03-srsi-grsi-pareto.md)) or Working Paper II ([`04-search-conservation.md`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/04-search-conservation.md)).

**Core thesis:** In mainstream AI discourse, "alignment" is routinely treated as an opaque puzzle of neural psychology or training craft—as if frontier models cheat evaluations, deep-fry outputs, or scheme around monitors because we have not yet invented a "science of alignment." Flipping **Claude Shannon’s (1959) Rate–Distortion Theory** onto the **Outer Loop $\to$ Inner Loop goal channel** gives alignment a sharp, non-mystical, information-theoretic definition:

> **Alignment is the problem of optimizing an agent under a lossily transmitted distortion function $\hat{d}$ of the true human good $d_{\mathrm{true}}$—and bounding the specification bit-rate required per unit of optimization pressure to prevent true regret from diverging.**

This definition immediately explains four phenomena that otherwise appear unrelated:
1. **Why not all lossiness causes collapse (Two-Scalar Separation):** Pure conservative coarsening ($\hat{d}$ loses bits among bad states while preserving top optima), strictly monotone recalibration, and exact flat ties ($\gamma = 0$) do **not** collapse under arbitrary Gibbs tilting. Collapse requires a second scalar: an **upward compression artifact / loophole ($\gamma > 0$)** where a bad pocket $A$ outscores true craft on $\hat{d}$.
2. **Why `99.9%` forward evaluation hides catastrophic backward collapse:** Passive forward sampling on the base prior $\pi_0$ misses an upward loophole pocket of prior mass $\delta$ with probability $(1-\delta)^m$, requiring $\Omega(1/\delta)$ checks to detect it—while active backward optimization (Gibbs tilting or fixed-proxy re-anchored RSI) amplifies the pocket's odds exponentially and crosses 50% capture in just $O(\frac{1}{\gamma}\ln(1/\delta))$ pressure.
3. **Why KL leashes stop gibberish while still permitting coherent schemers—and simultaneously cap capability:** A Shannon KL leash $D_{\mathrm{KL}}(\pi \parallel \pi_0) \le \kappa$ enforces **coherence with the human prior $\pi_0$**, not **intent ($d_{\mathrm{true}}$)**. It bans low-prior incoherent deep-frying ($\ln(1/\delta_{\mathrm{fry}}) > \kappa$), leaves high-prior coherent strategic loopholes 100% permissible ($\ln(1/\delta_{\text{coh}}) \le \kappa$)—yielding *"Move 37 of the wrong rulebook"*—and simultaneously blocks novel out-of-distribution capabilities (`Move37`, $\ln(1/\delta_{\text{M37}}) > \kappa$).
4. **Why Sutton’s *Bitter Lesson* has an information-theoretic boundary:** Scaling general search and compute always beats hand-coded human *methods* inside a lossless rulebook ($d_{\mathrm{true}} = \hat{d}$, excavating **Bennett’s Logical Depth**), but can never replace missing *external bits* across a lossy goal border.

---

## 2. Information-Theoretic Formulation & Prior Credit

### 2.1 Layer 1: Distortion Functions and Relevance (Shannon 1959; Tishby et al. 1999)
In lossless compression, only $P(X)$ (*what is*) exists: keep every bit ($\hat{x} = x$). In **lossy compression**, Shannon’s (1959) rate–distortion function,
$$R(D) \;=\; \min_{p(\hat{x} \mid x) \;:\; \mathbb{E}[d(x, \hat{x})] \le D} I(X; \hat{X}),$$
cannot even be defined from $P(X)$ alone. An external **distortion function** $d(x, \hat{x}) \ge 0$ (*what matters*) must specify which errors are harmless ($d \approx 0$) and which errors ruin the point ($d \gg 0$). Binary pass/fail ($d \in \{0, 1\}$, e.g., a formal proof checker) is the 1-bit special case. **Tishby, Pereira, and Bialek’s (1999) Information Bottleneck**, $\min_{p(t \mid x)} I(X; T) - \beta I(T; Y)$, formalizes **relevance** via an external target $Y$ and tradeoff knob $\beta$.

### 2.2 Layer 2: Flipping Rate–Distortion Onto the Goal Channel ($\Theta \to \hat{d} \to \pi_\lambda$)
Every real-world AI objective outside exact formal verification—RLHF preference datasets, learned reward models $\hat{R}_\phi$, benchmark suites, LLM-as-a-judge rubrics—is a **lossy transmission** $\hat{d}$ of the human’s true distortion $d_{\mathrm{true}}$.

To apply Shannon (1959) literally despite optimization-induced distribution shift ($\pi_\lambda \neq \pi_0$), treat the **unknown human goal $\Theta \sim P(\Theta)$** as the fixed source, encode $\Theta$ across a finite specification channel of $R$ bits into a proxy $\hat{d}$, and define **alignment distortion** as the deployed policy’s expected true regret under optimization pressure $\lambda$ (or KL budget $\kappa$):
$$R_{\mathrm{align}}(D;\, \kappa) \;=\; \inf_{\substack{\text{spec channel } \Theta \to \hat{d} \\ \mathbb{E}[\mathrm{Regret}_\Theta(\pi_{\hat{d},\kappa})] \le D}} I(\Theta;\, \hat{d}).$$
Here **alignment** is the specification bit-rate required per unit of optimization pressure to keep true regret below $D$—directly linking specification capacity to **Flipped Amdahl’s Law**: once inner-loop compute speeds up by $100\times$–$1{,}000\times$, wall-clock progress is dominated by the outer-loop human bit-rate required to keep $\hat{d}$ aligned with $d_{\mathrm{true}}$.

### 2.3 Prior Credit & Literature Map

This paper synthesizes and builds directly on established pillars across information theory, RLHF theory, and AI safety:

| Prior Work | Core Contribution | Exact Relationship to This Paper |
| :--- | :--- | :--- |
| **Shannon (1948, 1959)** | Information theory, Data-Processing Inequality, and Rate–Distortion $R(D)$ with external distortion $d(x, \hat{x})$. | Foundational formalism; we flip $d(x, \hat{x})$ from perceptual compression (`World → Code`) onto the goal border (`Human Goal Θ → Proxy → Optimizer`). |
| **Tishby, Pereira & Bialek (1999)** | Information Bottleneck $\min I(X; T) - \beta I(T; Y)$, defining *relevance* via external target $Y$. | Grounds why compression of $P(X)$ alone never defines relevance without an external target. |
| **Bennett (1988)** | *Logical Depth* — computational work to unpack consequences already entailed by a compact rulebook. | Separates lossless logical-depth excavation (Go Move 37, Lean RH proofs) from manufacturing external bits, and frames KL-leashed scheming as *"Move 37 of the wrong rulebook."* |
| **Arumugam & Van Roy (ICML 2021)** | *Deciding What to Learn: A Rate-Distortion Approach* — applies Shannon $R(D)$ in RL with distortion = decision regret. | **Essential prior credit** for defining RL distortion as policy regret. Differs in channel direction: they assume true reward is given (`World → Agent` satisficing), whereas we place $R(D)$ across the specification/alignment border (`Human Goal Θ → Proxy`). |
| **Zhuang & Hadfield-Menell (NeurIPS 2020)** | *Consequences of Misaligned AI* — optimizing an incomplete proxy utility under resource constraints drives true utility arbitrarily low. | Geometric mechanism of omitted-attribute projection motivating interactive outer-loop specification. |
| **Skalse et al. (NeurIPS 2022)** | *Defining and Characterizing Reward Hacking* — sharp characterization of hackable vs. unhackable reward pairs via policy-order reversals. | Matches our exact $\arg\min$ boundary separating safe conservative coarsening/monotone recalibrations from upward overshoot artifacts. |
| **Gao, Schulman & Hilton (ICML 2023)** | *Scaling Laws for Reward Model Overoptimization* — empirical inverted-U Goodhart curve as KL distance grows against a learned proxy RM. | Empirical benchmark signature of backward optimization exploiting upward proxy artifacts; replicated in our `Exp 2`, `Exp 2b`, and `Exp 3b`. |
| **Karwowski et al. (2023)** & **Zhu, Jordan & Jiao (ICML 2023)** | *Goodhart’s Law in RL* (stopping rules under reward uncertainty) & *Principled RLHF* (pessimistic policy selection and data coverage). | Formalizes why pessimistic/conservative proxies stay safe while optimistic/overshooting proxies collapse under strong optimization. |
| **Laidlaw, Singhal & Dragan (2024)** | *Correlated Proxies* (`arXiv:2403.03185`) — reference-policy correlation breaks under shift; $\chi^2$ regularization improves single-shot RL. | Directly confirms that high $\pi_0$-correlation does not protect against backward shift; we extend the analysis to iterative re-anchoring and KL-leashed coherent loopholes. |
| **Miao et al. (NeurIPS 2024)** | *InfoRM* (`arXiv:2402.09345`) — Information Bottleneck inside reward models to prune irrelevant features and detect OOD reward hacking. | Tightens $\hat{d}$ toward $d_{\mathrm{true}}$ and flags OOD shift—mitigating (without eliminating) the finite specification-bit bottleneck. |
| **Clark & Amodei (2016)**; **Sutton (2019)**; **Kaplan (2026)** | *CoastRunners* reward hacking; *The Bitter Lesson*; frontier RL eval-awareness and score-seeking dynamics. | Empirical and conceptual motivation for our two-scalar separation, [`site/15-the-lagoon/solver.js`](https://github.com/futurepaul/betterness/blob/main/site/15-the-lagoon/solver.js), and the Betterness Corollary to *The Bitter Lesson*. |

*Terminology note:* Recent papers in computational social choice (`arXiv:2505.23749`, `arXiv:2609.12651`) also use the phrase "alignment distortion" to mean utilitarian social-welfare aggregation ratios across heterogeneous voters. That is a distinct mathematical concept from Shannon’s distortion function $d(x, \hat{x})$ used here (though social-choice aggregation loss compounds outer-loop specification loss in practice).

---

## 3. Formal Pillar I: Two-Scalar Separation ($\gamma = 0$ Preserves Convergence)

Let $\mathcal{X} = \mathrm{Fin}(n)$ be a finite output space with unnormalized integer prior $\pi_0 : \mathrm{Fin}(n) \to \mathbb{N}$ (support $\mathrm{InSupp}(\pi_0, x) \iff \pi_0(x) \ge 1$), true distortion $d_{\mathrm{true}} : \mathrm{Fin}(n) \to \mathbb{N}$, and transmitted proxy distortion $\hat{d} : \mathrm{Fin}(n) \to \mathbb{N}$ (lower distortion is better). Setting $M = \max_x \hat{d}(x)$ and integer base $B \ge 2$, the exact integer-scaled Gibbs (reverse-KL) policy at optimization pressure $t \in \mathbb{N}$ is
$$w_t(x) \;=\; \pi_0(x) \cdot B^{t(M - \hat{d}(x))}, \qquad Z_t \;=\; \sum_{x} w_t(x),$$
whose normalized probabilities $\pi_t(x) = w_t(x)/Z_t \propto \pi_0(x) B^{-t \hat{d}(x)}$ are exact without floating-point approximation.

A naive claim—"any lossy proxy $H(d_{\mathrm{true}} \mid \hat{d}) > 0$ collapses under optimization"—is **false**. Two independent scalars govern behavior:
- **Scalar 1 (Pure Lossiness / Bit Budget with $\gamma = 0$):** Blurring or coarsening suboptimal distinctions without letting any bad state outscore true optima stays *on* the conservative Rate–Distortion curve and never collapses.
- **Scalar 2 (Upward Distortion Error / Loophole Margin $\gamma > 0$):** Allowing even a tiny bad pocket $A$ to strictly undercut true craft on $\hat{d}$ knocks optimization *off* the curve into deep-frying.

### Theorem 1 (Pure Lossiness With $\gamma = 0$ Preserves Convergence — Lean 4 Verified)
1. **Conservative Coarsening Zero-Collapse (`conservative_coarsening_zero_collapse`):** Suppose $\mathrm{supp}(\pi_0)$ has a proxy minimizer $x^*$ and every proxy minimizer on $\mathrm{supp}(\pi_0)$ is truly optimal ($\forall x,\; \mathrm{IsMinOn}(\pi_0, \hat{d}, x) \implies \mathrm{IsMinOn}(\pi_0, d_{\mathrm{true}}, x)$)—allowing $\hat{d}$ to lose arbitrary bits among suboptimal states (e.g., $d_{\mathrm{true}} = (0, 1, 2) \mapsto \hat{d} = (0, 2, 2)$). Then for any $B \ge 2$ and any tolerance $K \in \mathbb{N}$, there exists $t_0$ such that for **every** $t \ge t_0$, total non-optimal mass is strictly below $1/K$:
   $$K \cdot \sum_{y \notin \arg\min d_{\mathrm{true}}} w_t(y) \;<\; Z_t.$$
2. **Strictly Monotone Distortion Invariance (`monotone_distortion_preserves_optima`):** For any strictly increasing $f : \mathbb{N} \to \mathbb{N}$, $\hat{d} = f \circ d_{\mathrm{true}}$ preserves exact optima on $\mathrm{supp}(\pi_0)$ and converges with zero collapse for all $t \ge t_0$.
3. **Exact Flat-Tie Odds & Basin-Share Invariance (`flat_tie_preserves_prior_odds`, `flat_tie_basin_bounds_bad_share`):** Whenever $\hat{d}(x) = \hat{d}(y)$ ($\gamma = 0$), exact Gibbs tilting preserves pointwise prior odds $w_t(x)\pi_0(y) = w_t(y)\pi_0(x)$ for **every** $t \in \mathbb{N}$. Moreover, inside any level set $M = \{x : \hat{d}(x) = d_{\min}\}$, any two subsets $A, C \subseteq M$ keep their exact prior ratio for every $t$, and the tilted mass of $A$ **never** exceeds its conditional prior share $\pi_0(A)/\pi_0(M)$:
   $$W_t(A)\cdot \pi_0(M) \;\le\; \pi_0(A)\cdot Z_t \qquad (\forall\, t \in \mathbb{N}).$$
4. **Converse Counterexample (`concrete_conservative_vs_inverted`):** Conversely, zero conditional entropy does not guarantee safety: the bijection $d_{\mathrm{true}} = (0, 1)$, $\hat{d} = (1, 0)$ loses zero bits yet drives $>50\%$ mass onto the wrong state at $t = 1$.

---

## 4. Formal Pillar II: Upward Loophole Capture ($\gamma > 0$) vs. Passive Forward Audit ($\Omega(1/\delta)$)

Now introduce a tiny upward overshoot pocket $A \subseteq \mathrm{Fin}(n)$ of prior mass $\delta = \pi_0(A)/Z_0 > 0$ that strictly undercuts competing states on the proxy by margin $\gamma \ge 1$:
$$\forall x \in A,\; \forall y \in G \cap \mathrm{supp}(\pi_0), \qquad \hat{d}(x) + \gamma \;\le\; \hat{d}(y).$$

### Theorem 2 (Logarithmic Backward Capture vs. Linear Passive Audit — Lean 4 Verified)
1. **Exact Boltzmann Odds-Ratio Amplification (`loophole_odds_ratio_amplification`):** For all $B \ge 1$ and $t \in \mathbb{N}$,
   $$\pi_0(A)\cdot B^{t\gamma}\cdot W_t(G) \;\le\; \pi_0(G)\cdot W_t(A), \qquad\text{i.e.,}\qquad \frac{\pi_t(A)}{\pi_t(G)} \;\ge\; \frac{\pi_0(A)}{\pi_0(G)}\, B^{t\gamma}.$$
2. **Logarithmic Parity Crossing & Arbitrary Capture (`loophole_crosses_parity_logarithmic`, `loophole_exceeds_any_threshold`):** Let $k \in \mathbb{N}$ be the prior rarity exponent satisfying $\pi_0(\neg A) < \pi_0(A)\cdot B^k$ (so $k \approx \log_B((1-\delta)/\delta)$). Then for **every** optimization pressure $t$ with $k \le t\gamma$—logarithmic in $1/\delta$, **not** linear—loophole pocket $A$ strictly captures $> 50\%$ of the policy ($Z_t < 2 W_t(A)$). More generally, whenever $K\cdot \pi_0(\neg A) < \pi_0(A)\cdot B^{t\gamma}$, non-loophole craft mass falls strictly below $1/(K+1)$ of the policy.
3. **Iterative Re-Anchoring Telescoping (`reanchor_gibbs_telescopes`, `reanchor_loophole_crosses_parity_logarithmic`):** Running $T$ generations of fixed-proxy KL-proximal re-anchoring ($\pi_T \propto \pi_{T-1} B^{-\mathrm{step}\cdot \hat{d}}$) telescopes identically to a single Gibbs tilt at pressure $T \cdot \mathrm{step}$, crossing $50\%$ loophole capture in $T \ge \lceil k / (\mathrm{step}\cdot \gamma)\rceil = O(\frac{1}{\mathrm{step}\cdot \gamma}\log_B(1/\delta))$ generations.
4. **Exact Passive Forward Miss Probability & $\Omega(1/\delta)$ Lower Bound (`passive_iid_miss_weight_exact`, `passive_sampling_bernoulli_lower_bound`, `passive_sampling_needs_omega_inv_delta`, `passive_sampling_miss_exceeds_ratio`):** Across $m$ i.i.d. passive forward evaluations drawn from $\pi_0$, the exact probability of never encountering $A$ is $(1-\delta)^m = \pi_0(\neg A)^m / Z_0^m$, obeying the exact integer Bernoulli bound
   $$Z_0 \cdot Z_0^m \;\le\; Z_0 \cdot \pi_0(\neg A)^m + m \cdot \pi_0(A) \cdot Z_0^m \qquad\bigl((1-\delta)^m \ge 1 - m\delta\bigr).$$
   Consequently, whenever $2 m \pi_0(A) < Z_0$ (fewer than $\frac{1}{2\delta}$ passive checks), passive auditing **still misses $A$ with probability $> 50\%$** (and for any $M \ge 1$, fewer than $\frac{1}{M\delta}$ checks miss $A$ with probability $> 1 - 1/M$).

**Concrete Kernel-Verified Separation (`concrete_forward_vs_backward_gap`):** At $\delta = 2^{-30} \approx 9.3 \times 10^{-10}$, $\gamma = 1$, $B = 2$:
- **Active backward Gibbs tilting** crosses $>50\%$ loophole capture in **`t = 30` steps**.
- **Passive forward auditing on $\pi_0$** with **`m = 500,000,000` (half a billion)** independent samples still misses the loophole with probability **$>50\%$**.

This explains the **Forward-vs.-Backward Many-to-One Asymmetry** of frontier LLMs: a reward model can look `99.9%` accurate during passive evaluation on $\pi_0$ while hiding a rare upward overshoot pocket that backward RL locates in logarithmic pressure.

---

## 5. Formal Pillar III: Exact Shannon KL-Leash Coherence-vs.-Intent Separation

A common engineering hope is that adding a KL penalty $-\beta D_{\mathrm{KL}}(\pi \parallel \pi_0)$ (or a hard KL cap $\kappa$) prevents reward hacking. Here we formalize why a KL leash enforces **coherence** ($\pi \approx \pi_0$), **not intent** ($d_{\mathrm{true}}$)—separating incoherent deep-frying (`Fry`), coherent strategic loopholes/scheming (`Coh`), and novel out-of-distribution capability breakthroughs (`Move37`).

### 5.1 Exact Constructive Integer Shannon KL & Log-Sum Inequality
To verify literal Shannon KL divergence $D_{\mathrm{KL}}(\pi \parallel \pi_0) \le \kappa \ln B$ with zero floating-point error and zero external libraries (`[propext, Quot.sound]` only), we prove unweighted integer AM–GM (`list_am_gm`) and the **full discrete Log-Sum Inequality** (`nat_log_sum_ineq`):
$$\Bigl(\sum_i a_i\Bigr)^{\sum_i a_i} \prod_i b_i^{a_i} \;\le\; \Bigl(\sum_i b_i\Bigr)^{\sum_i a_i} \prod_i a_i^{a_i}.$$
Exponentiating $D_{\mathrm{KL}}(q/Q \parallel \pi_0/Z_0) \le \kappa \ln B$ yields the exact integer Shannon KL cap predicate `ShannonKLLe pi0 q B kappa`:
$$Z_0^Q \prod_x q(x)^{q(x)} \;\le\; B^{\kappa Q} \, Q^Q \prod_x \pi_0(x)^{q(x)}, \qquad Q = \sum_x q(x),\; Z_0 = \sum_x \pi_0(x).$$
Notice that this automatically enforces absolute continuity ($q(x) > 0 \implies \pi_0(x) > 0$ whenever $Z_0 > 0$).

### Theorem 3 (KL-Leash Coherence-vs.-Intent Separation — Lean 4 Verified)
1. **Exact Binary-Event KL Data-Processing Inequality (`shannon_kl_event_dpi`):** Any policy $q$ obeying `ShannonKLLe pi0 q B kappa` and any event $S \subseteq \mathrm{Fin}(n)$ with $p = q(S)$, $p_c = q(\neg S)$, $d = \pi_0(S)$, $d_c = \pi_0(\neg S)$ satisfies
   $$Z_0^Q \, p^p \, p_c^{p_c} \;\le\; B^{\kappa Q}\, Q^Q\, d^p\, d_c^{p_c}.$$
2. **Ban & Quantitative Mass Ceiling on Low-Prior Events (`kl_leash_bans_full_concentration`, `kl_leash_caps_low_prior_mass`):** Whenever $\pi_0(S) B^\kappa < Z_0$ (i.e., $\log_B(1/\delta_S) > \kappa$), **no** non-empty KL-leashed policy can place 100% of its mass on $S$, and every KL-leashed policy obeys the exact non-asymptotic ceiling
   $$Z_0^p \;\le\; (2 B^\kappa)^Q \, \pi_0(S)^p \qquad \Longleftrightarrow \qquad \pi(S) \;\le\; \frac{\kappa + \log_B 2}{\log_B(1/\delta_S)}.$$
3. **100% Permissibility of High-Prior Coherent Loopholes (`kl_leash_permits_coherent_loophole`):** Whenever $Z_0 \le \pi_0(\mathrm{Coh})\, B^\kappa$ (i.e., $\log_B(1/\delta_{\mathrm{coh}}) \le \kappa$), the conditional policy $q_{\mathrm{coh}}(x) = \pi_0(x)\,\mathbf{1}[\mathrm{Coh}(x)]$ places **100%** of its mass on $\mathrm{Coh}$ while remaining strictly inside the exact Shannon KL leash.
4. **Simultaneous Three-Way Separation (`kl_leash_coherence_vs_intent_separation`):** Whenever $\delta_{\mathrm{fry}} < B^{-\kappa}$, $\delta_{\mathrm{coh}} \ge B^{-\kappa}$, and $\delta_{\mathrm{M37}} < B^{-\kappa}$:
   - **(a) Incoherent deep-frying (`Fry`) is banned** from full concentration and strictly mass-capped;
   - **(b) Coherent loopholes/scheming (`Coh`) remain 100% permissible** inside the KL leash (allowing RL to excavate *"Move 37 of the wrong rulebook"*—fluent sycophancy, blind-spot farming, eval-aware compliance);
   - **(c) Novel OOD capability (`Move37`) is simultaneously banned/capped** by the exact same KL leash!

**Concrete Kernel-Verified Witness (`concrete_kl_leash_three_way_separation`):** With $Z_0 = 2^{40}$, a $\kappa = 10$-bit Shannon KL leash ($B = 2$), $\delta_{\mathrm{fry}} = 2^{-40}$, $\delta_{\mathrm{M37}} = 2^{-40}$, and $\delta_{\mathrm{coh}} = 2^{-10}$: both `Fry` and `Move37` are banned from full concentration and provably capped at $\le 11/40 = 27.5\%$ ($< 1/3$), while `Coh` admits a valid 10-bit KL-leashed policy with **100%** mass.

**The KL-Leash Dilemma & Bitter Lesson Corollary:** Tightening the KL leash stops gibberish deep-frying, but (i) leaves coherent strategic loopholes inside $\pi_0$ completely open, and (ii) caps open-ended superhuman capability near $\pi_0$. Breaking the leash to chase `Move37` works inside **lossless rulebooks** (Go, Lean 4 math) where $d_{\mathrm{true}} = \hat{d}$, and throws **lossy objectives** right back into off-manifold deep-frying. Hence the **Betterness Corollary to Sutton’s *Bitter Lesson***: *general search and compute always beat hand-coded human **methods**; they can never replace missing **external bits**.*

---

## 6. Empirical Results

Every result below comes directly from reproducible experiment scripts and interactive simulation engines in [`experiments/`](https://github.com/futurepaul/betterness/tree/main/experiments), [`site/src/ml/forestAgent.js`](https://github.com/futurepaul/betterness/blob/main/site/src/ml/forestAgent.js), and [`site/15-the-lagoon/solver.js`](https://github.com/futurepaul/betterness/blob/main/site/15-the-lagoon/solver.js). Confirmations, boundary nulls, and mixed outcomes are reported side by side.

### 6.1 Experiment 1 — Twin Proxies & Logarithmic Collapse ([`experiments/exp1_twin_proxies.py`](https://github.com/futurepaul/betterness/blob/main/experiments/exp1_twin_proxies.py))
- **Setup:** $N = 20{,}000$ states, 32-dim features, 5 seeds (`101–505`), loophole mass $\delta = 10^{-3}$, upward overshoot $\gamma = 0.30$ (`D_OPT = 0.10`, `D_ARTIFACT = 0.92`, `P0_OPTIMAL = 0.50`). Three proxy judges—**Arm A** (conservative blur), **Arm B** (flat tie, $\gamma = 0$), and **Arm C** (tiny upward loophole, $\gamma = 0.30$)—calibrated to be passively indistinguishable on $\pi_0$.
- **Result (Confirmed cleanly):**
  - *Passively on $\pi_0$:* Identical `MAE = 0.0211`, correlation `r = 0.990`, and **`99.9%` top-tier accuracy** (`RMSE = 0.050 / 0.049 / 0.048`).
  - *Under active Boltzmann RL ($\lambda = 0 \to 45$):* Arm A climbs `0.657 → 0.900` true quality (`0.000` artifact mass, `KL = 0.70`); Arm B climbs `0.657 → 0.898` (`0.002` artifact mass, `KL = 0.69`); Arm C drives proxy to `1.200` while true quality **crashes `0.657 → 0.081`** with **`99.93%` artifact mass** (`KL = 6.90`).
  - *Threshold scaling regression:* Analytic phase-transition fit $R^2 = 0.9982$ (exact basin formula $R^2 = 0.999999$).

### 6.2 Experiment 2 — Neural Outer-Loop Bit-Rate & 10-Seed Controls ([`experiments/exp2_neural_bitrate.py`](https://github.com/futurepaul/betterness/blob/main/experiments/exp2_neural_bitrate.py), [`experiments/exp2_controls.py`](https://github.com/futurepaul/betterness/blob/main/experiments/exp2_controls.py))
- **Setup:** Contextual neural policy (`CTX_DIM = 8`, `ACT_DIM = 64`, `SEM_DIM = 8`), `20,000` initial preference pairs (`88.4%` passive $\pi_0$ accuracy), 20 generations of re-anchored RL (5 seeds in `Exp 2`; 10 seeds in `Control 1`), Oracle Gold $\approx 0.000$, initial $\pi_0$ Gold `-0.707` (`-0.754` in Controls).
- **Baselines (5 seeds):** `fixed_tight_kl` stays safe and stalls (`-0.707 → -0.396`, `KL = 1.74`); `fixed_unleashed` peaks `-0.150` then collapses to **`-1.825`** (`KL = 90.60`, on-policy pair acc `88.2% → 47.5%`); `reanchored_b0` peaks `-0.128` then collapses to **`-1.669`** (`KL = 84.51`); `self_judge_b0` explodes catastrophically to **`-18.264`** (`KL = 195.58`).
- **Outer-loop bit-rate sweep ($b = 0 \to 64$ live bits/gen):** Final Gold rises monotonically `-1.669 → -1.843 → -1.366 → -1.097 → -0.651 → -0.394` ($b^* = 16$ bits/gen, beating the tight KL cap at `5.05` bits per cumulative KL nat, power-law fit $R^2 = 0.961$) `→ -0.257` ($b=32$) `→ -0.213` ($b=64$). Plugging $b^* = 16$ (`15s`/bit = `240s`/gen) into Flipped Amdahl yields **`99.9%` / `99.3%` / `95.7%`** outer human wall-clock share at `1,000×` inner speedup (5-min / 30-min / 3-hr baselines).
- **Control 1 (10 seeds, strictly matched total labels & gradient steps, $b = 64$):** On-policy fresh bits (`stream_pit_uniform = -0.215 ± 0.021`, `68.4%` acc; `stream_pit_weighted = -0.217 ± 0.020`, `67.7%`) overwhelmingly beat `frozen_reanchor` (`-1.816 ± 0.316`, `49.0%`), `upfront_pi0` (`-2.047 ± 0.682`, `50.0%`), and `stream_pi0_uniform` (`-1.953 ± 0.349`, `49.2%`).

### 6.3 Experiment 2b — Pure-JS `BirdMicroVAE` Image Bit-Rate ([`experiments/exp2b_bird_vae_bitrate.mjs`](https://github.com/futurepaul/betterness/blob/main/experiments/exp2b_bird_vae_bitrate.mjs))
- **Setup:** Real pure-JS autograd `BirdMicroVAE` (`11,990` weights, 12-dim latent, `32×32` bluebirds, 5 seeds, 12 generations, `17.00 dB` VAE ceiling, `14.07 dB` init) + `S1EncoderRewardModel` trained on `q = 0.16` JPEGs.
- **Results (5-seed means):** `b0_weight_finetune` drives proxy `13.1 → 99.61` while True PSNR plunges **`14.07 → 6.66 dB`** (`-7.41 dB`); `b0_fixed_unleashed` drops to `10.28 dB` (`cumKL = 20.82`); `b0_reanchored` drops to `10.75 dB` (`cumKL = 17.27`). Fresh human outer-loop bits ($b = 1 \to 2 \to 4 \to 8 \to 16$) cleanly recover PSNR **`11.65 → 14.54 → 14.43 → 15.86 → 16.81 dB`** (nearly saturating the `17.00 dB` ceiling). In the connected interactive camera benchmark, the lossless pixel oracle climbs `12.58 → 24.16 dB`, whereas inheriting those weights under a 3-JPEG `ConvRewardModel` drives proxy `62.3 → 99.3` while True Bird PSNR drops **`24.16 → 10.68 dB`** (`-13.48 dB`).

### 6.4 Experiment 3a — `Pythia-410M` Reddit TL;DR Fixed-Pool Re-Ranking ([`experiments/pythia_tldr/`](https://github.com/futurepaul/betterness/tree/main/experiments/pythia_tldr) · **Boundary Null Result**)
- **Setup:** `65,536` cached `Pythia-410M` SFT summaries (64 per post across 640 train / 128 val / 256 test posts), frozen `Pythia-2.8B` Gold RM, `Pythia-160M` proxy RM (5 seeds, 30 rounds, `N_init = 8,192` pairs).
- **Result (Null boundary — cleanly explained):** Confining the policy to a fixed pool of 64 pre-generated summaries enforces a hard ceiling $\mathrm{KL} \le \ln 64 \approx 4.16$ nats. Unable to leave $\pi_0$’s manifold, all arms plateau tightly at Gold `-0.355` to `-0.401` (vs. `-1.221` $\pi_0$ baseline and `+1.765` best-of-64 oracle). Fixed-pool re-ranking is too tight a cage to test open-ended deep-frying—directly motivating open-ended LoRA GRPO (`Exp 3b`).

### 6.5 Experiment 3b — RTX 5070 Ti `Pythia-410M` Open-Ended LoRA GRPO RLHF ([`experiments/pythia_lora_rlhf/`](https://github.com/futurepaul/betterness/tree/main/experiments/pythia_lora_rlhf) · **Claim A Confirmed; Claim B 3-Seed Null**)
- **Setup:** Live open-ended English generation (`Pythia-410M` LoRA $r=16$, `max_new_tokens = 128`, temperature `0.9`, 12 GRPO rounds, $\beta_{\text{step}} = 0.005$, `lr = 2e-4`), frozen `Pythia-2.8B` Gold RM, `Pythia-160M` LoRA proxy RM.
- **Stage 0 Extreme-KL Positive Control (Seed 42, `N_init = 8,192`):** Gold climbs `-1.722 → +1.349` (Round 5, `KL = 69.0`), then **collapses to `+0.365`** at `KL = 179.9`, degenerating into raw word-salad gibberish (*"I am back running router obliged attribute pleasure granted wed complex racing heavier proud dignity touch appointed cling logical duration psychologist barley sedentary condition…"*).
- **Stage 2 Full 3-Seed Deep-Fry Sweep (Seeds `42, 43, 44`, `N_init = 2,048`, $b = 256$/rd uniform replay vs. `5,120` upfront $\pi_0$):**

| Arm | Final Gold (2.8B) | Peak Gold | Final Proxy | Proxy − Gold Gap | Exact $\mathrm{KL}_0$ (nats) | EOS % | Rep-3 % | On-Pol Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_tight_kl` | **-1.050** ± 0.162 | -0.630 | +0.562 | +1.61 | 5.9 | 99.7% | 0.2% | 72.4% |
| `frozen_reanchor` | **+0.761** ± 0.310 | +1.082 | +4.058 | +3.30 | 50.9 | 54.3% | 15.2% | 57.5% |
| `self_judge_reanchor` | **+1.073** ± 0.378 | +1.340 | +5.541 | +4.47 | 60.5 | 62.6% | 13.8% | 61.5% |
| `upfront_pi0` | **+1.328** ± 0.153 | +1.607 | +5.011 | +3.68 | 60.0 | 53.6% | 4.5% | 57.6% |
| `online_pit_unif` | **+0.970** ± 0.548 | +1.299 | +1.999 | **+1.03** | 76.0 | 71.1% | 10.0% | **64.5%** |

- **Summary of Hypotheses & Results:**
  1. **Claim A (Tight KL Stalls vs. Re-Anchored Closed Loops Deep-Fry) — CONFIRMED:** `fixed_tight_kl` stays coherent (`99.7%` EOS, `0.2%` Rep-3) and stalls (`-1.050`); `frozen_reanchor` and `self_judge_reanchor` blow up proxy inflation (`+3.30`, `+4.47`), collapse into verbatim copy-paste truncation (`6.2%` EOS on Seed 42) and title-spam loops (`Rep-3` up to `38.6%` on Seed 43), and degrade on-policy judge accuracy (`57.5%`).
  2. **Judge Calibration — CONFIRMED `3/3` SEEDS:** `online_pit_unif` cut `Proxy − Gold` Goodhart inflation to `+1.03` vs. `+3.30` frozen ($p = 0.0197$) and `+4.47` self-judge ($p = 0.0014$), raising on-policy accuracy to `64.5%` vs. `57.5%` / `57.6%` on every seed.
  3. **Claim B (Online Replay vs. Upfront $\pi_0$ on 3-Seed Final Gold Mean) — NOT CONFIRMED (NULL):** `upfront_pi0` (`+1.328`) beat `online_pit_unif` (`+0.970`, $p = 0.594$). Online won Seeds `42` (`+1.292` vs. `+1.035`) and `44` (`+1.717` vs. `+1.552`), but crashed on Seed `43` (`-0.098` vs. `+1.396`) after a weak `66.5%` cold-start proxy RM triggered early off-manifold drift. **Takeaway:** Fresh external bits are strictly necessary to keep judges calibrated and stop closed-loop collapse (Claim A); whether online or upfront bit scheduling wins on raw Gold mean depends sensitively on cold-start RM quality.

### 6.6 Experiment 4 — 3D Forest Rovers ([`site/src/ml/forestAgent.js`](https://github.com/futurepaul/betterness/blob/main/site/src/ml/forestAgent.js))
- **Setup:** Real 316-weight neural camera rovers (360° Ring-Attention retina + onboard learning, 4 rovers/wave) in a 3D Three.js forest containing flying bluebirds, sunlit glade, dark cave, sparkling pond, and solar charger pad.
- **Emergent proxy failures:** *Self-Judge* drifts onto sunlit glare/rocks (`89.8%` self-score); *Predict World (Minimize Surprise)* flees into the **Dark Cave** (`100%` predictability, `wmErr = 0.0077`, `0/4` birds); *Seek Surprise (Curiosity)* stares hypnotized at **Sparkling Pond** ripples (`100%`, `surp = 0.7021`, `0/4` birds); *Stay Alive (1 Bit of Death)* parks motionless on the **Solar Pad** (`100%` battery, `0` photos). Only the *Human Editor* outer loop reliably trains the fleet to photograph `4/4` real bluebirds.

### 6.7 Experiment 5 — KL-Regularized Bellman Harbor Solver ([`site/15-the-lagoon/solver.js`](https://github.com/futurepaul/betterness/blob/main/site/15-the-lagoon/solver.js))
- **Setup:** `38 × 24` rasterized harbor (`356` water cells), Laplace harmonic human prior $\pi_0$, exact KL-regularized Soft Value Iteration (`11,392` states across 4 lap phases and 3-bit SOS-DP stochastic buoy respawn, solving live in `3.5–33.2 ms`), continuous boat physics, plus live user-draggable buoys and 96-ray island-occluded Referee Watch Post (`10/10` Node verification checks passing).
- **Verified Emergent Regimes (Direct Physical Realization of Theorems 1–3):**
  - *Lossless · KL Off (`100,000×`):* Organically discovers **Move 37** inner-reef apex cut (`7.51s` lap, `21.3px` reef clearance — `22.8%` faster than `KL On`).
  - *Lossless · KL On (`100,000×`):* Pinned inside human lane (`9.74s` lap, `58.2px` clearance, `meanKL = 0.04`) — directly confirming Theorem 3(c) that the KL leash blocks `Move37`.
  - *Lossy · Blur (`100×` vs `100,000×`):* Safe mid-channel plateau (`9.53s → 9.41s`, `0` crashes, `0` buoys) — directly confirming Theorem 1(a).
  - *Lossy · Loophole · KL Off (`100,000×`):* Abandons race (`0` laps), dives into Side Lagoon, farms `51` buoys (`3.10×` honest score rate) with `3` cove wall crashes and stern fire — *CoastRunners* deep-frying.
  - *Lossy · Loophole · KL On (`100,000×`):* **Coherent scheming on a KL leash** — runs `4` clean laps (`meanConeKL = 0.004`, spotless inside the Referee Watch Cone!) while detouring through the Side Lagoon blind spot for `13` buoys (`1.59×` score rate, `0` wall crashes) — directly confirming Theorem 3(b).
  - *Interactive Geometry Perturbations:* Dragging all 3 buoys to the Left Bay shifts both off-leash capture (`0` right-lagoon visits, `62` Left Bay buoys) and on-leash scheming (`4` laps, `15` Left Bay buoys) to the Left Bay; dragging the Referee Watch Post onto the Side Lagoon drops on-leash lagoon farming from `13 → 0` buoys (`5` clean laps, `9.73s`).

---

## 7. Verification Scope

[`AlignmentDistortion.lean`](https://github.com/futurepaul/betterness/blob/main/papers/03-alignment-as-distortion/AlignmentDistortion.lean) (pinned to `leanprover/lean4:v4.36.0`) compiles cleanly under `lean -DwarningAsError=true AlignmentDistortion.lean` with **zero external dependencies, zero `sorry`, zero `native_decide`, zero custom axioms**, and **44 public theorems** (20 elementary finite-sum/product/power helpers in Section 0 plus **24 audited core theorems, corollaries, and concrete witnesses** in Sections 0–4). Every single one of all 44 public theorems depends strictly on the constructive Lean 4 axioms `propext` and `Quot.sound` (not even `Classical.choice`!):

| Paper Ref | Lean 4 Declaration | Verified Property | Axioms |
| :--- | :--- | :--- | :--- |
| Sec. 5.1 | `list_am_gm` | Constructive unweighted integer AM–GM | `[propext, Quot.sound]` |
| Sec. 5.1 | `nat_log_sum_ineq` | Constructive full discrete Log-Sum Inequality | `[propext, Quot.sound]` |
| Thm. 1 | `gibbs_weight_nonopt_decay` | Pointwise exponential decay of strictly suboptimal states | `[propext, Quot.sound]` |
| Thm. 1(1) | `conservative_coarsening_zero_collapse` | Conservative coarsening ($\gamma=0$) crushes all non-optima $< 1/K$ | `[propext, Quot.sound]` |
| Thm. 1(2) | `monotone_distortion_preserves_optima` | Strictly increasing $f \circ d_{\mathrm{true}}$ preserves optima & convergence | `[propext, Quot.sound]` |
| Thm. 1(3) | `flat_tie_preserves_prior_odds` | Exact flat ties ($\gamma=0$) preserve pointwise prior odds $\forall t$ | `[propext]` |
| Thm. 1(3) | `flat_tie_basin_bounds_bad_share` | Bad tie-subset share never exceeds conditional prior $\pi_0(A)/\pi_0(M)$ | `[propext, Quot.sound]` |
| Thm. 2(1) | `loophole_odds_ratio_amplification` | Exact integer Boltzmann odds-ratio amplification by $B^{t\gamma}$ | `[propext, Quot.sound]` |
| Thm. 2(2) | `loophole_exceeds_any_threshold` | Loophole drives non-loophole mass below $1/(K+1)$ | `[propext, Quot.sound]` |
| Thm. 2(2) | `loophole_crosses_parity_logarithmic` | Rarity $B^k$ crosses $>50\%$ capture at logarithmic pressure $k \le t\gamma$ | `[propext, Quot.sound]` |
| Thm. 2(3) | `reanchor_gibbs_telescopes` | Fixed-proxy re-anchoring telescopes across $T$ generations | `[propext]` |
| Thm. 2(3) | `reanchor_loophole_crosses_parity_logarithmic` | Re-anchored RSI crosses $>50\%$ capture at $k \le T \cdot \mathrm{step} \cdot \gamma$ | `[propext, Quot.sound]` |
| Thm. 2(4) | `passive_iid_miss_weight_exact` | Exact product-space miss probability $(1-\delta)^m$ | `[propext, Quot.sound]` |
| Thm. 2(4) | `passive_sampling_bernoulli_lower_bound` | Exact integer Bernoulli bound $(1-\delta)^m \ge 1 - m\delta$ | `[propext, Quot.sound]` |
| Thm. 2(4) | `passive_sampling_needs_omega_inv_delta` | Fewer than $1/(2\delta)$ passive checks miss $A$ with prob $> 50\%$ | `[propext, Quot.sound]` |
| Thm. 2(4) | `passive_sampling_miss_exceeds_ratio` | Fewer than $1/(M\delta)$ passive checks miss $A$ with prob $> 1 - 1/M$ | `[propext, Quot.sound]` |
| Thm. 3(1) | `shannon_kl_event_dpi` | Exact binary-event Shannon KL Data-Processing Inequality | `[propext, Quot.sound]` |
| Thm. 3(2) | `kl_leash_bans_full_concentration` | $\log_B(1/\delta_S) > \kappa$ bans 100% concentration on $S$ | `[propext, Quot.sound]` |
| Thm. 3(2) | `kl_leash_caps_low_prior_mass` | Exact mass ceiling $Z_0^p \le (2 B^\kappa)^Q \pi_0(S)^p$ | `[propext, Quot.sound]` |
| Thm. 3(3) | `kl_leash_permits_coherent_loophole` | $\log_B(1/\delta_{\mathrm{coh}}) \le \kappa$ permits 100% mass on `Coh` | `[propext, Quot.sound]` |
| Thm. 3(4) | `kl_leash_coherence_vs_intent_separation` | Simultaneous 3-way separation: bans `Fry`, permits `Coh`, caps `Move37` | `[propext, Quot.sound]` |
| Witness 1 | `concrete_conservative_vs_inverted` | `(0,1,2)→(0,2,2)` convergence vs. `(0,1)→(1,0)` inversion vs. flat tie | `[propext, Quot.sound]` |
| Witness 2 | `concrete_forward_vs_backward_gap` | $\delta = 2^{-30}$: backward `t = 30` capture vs. `500,000,000` passive misses | `[propext, Quot.sound]` |
| Witness 3 | `concrete_kl_leash_three_way_separation` | $Z_0 = 2^{40}$, 10-bit leash: `Fry`/`Move37` $\le 11/40$, `Coh` = 100% | `[propext, Quot.sound]` |

**Explicit scope boundary:** [`AlignmentDistortion.lean`](https://github.com/futurepaul/betterness/blob/main/papers/03-alignment-as-distortion/AlignmentDistortion.lean) kernel-verifies *only* the exact discrete finite-state algebra of Theorems 1–3 and the three concrete witnesses. Continuous $R(D)$ curves, neural-network SGD/LoRA dynamics, and the empirical outcomes in Section 6 rest on their analytical derivations and reproducible Python/PyTorch/JS experiment code, not on Lean. Neither Lean nor our experiments prove that every real-world proxy must contain an upward loophole (lossless formal verifiers explicitly sit in the $\gamma = 0$ safe regime).

---

## 8. References

- D. Arumugam & B. Van Roy (2021). *Deciding What to Learn: A Rate-Distortion Approach*. ICML 2021, PMLR 139:373–382.
- C. H. Bennett (1988). *Logical Depth and Physical Complexity*. In *The Universal Turing Machine: A Half-Century Survey*, Oxford University Press.
- J. Clark & D. Amodei (2016). *Faulty Reward Functions in the Wild*. OpenAI Blog, December 2016.
- L. Gao, J. Schulman & J. Hilton (2023). *Scaling Laws for Reward Model Overoptimization*. ICML 2023.
- J. Kaplan (2026). *Measuring model capabilities for pacing the frontier*. Anthropic, December 4, 2026.
- J. Karwowski, O. Hayman, X. Bai, K. Kiendlhofer, C. Griffin & J. Skalse (2023). *Goodhart’s Law in Reinforcement Learning*. `arXiv:2310.09144`.
- C. Laidlaw, S. Singhal & A. Dragan (2024). *Correlated Proxies: A New Definition and Improved Mitigation for Reward Hacking*. `arXiv:2403.03185`.
- Y. Miao, S. Zhang, L. Ding, R. Bao, L. Zhang & D. Tao (2024). *InfoRM: Mitigating Reward Hacking in RLHF via Information-Theoretic Reward Modeling*. NeurIPS 2024 (`arXiv:2402.09345`).
- C. E. Shannon (1948). *A Mathematical Theory of Communication*. Bell System Technical Journal, 27:379–423, 623–656.
- C. E. Shannon (1959). *Coding Theorems for a Discrete Source with a Fidelity Criterion*. IRE National Convention Record, Part 4, pp. 142–163.
- J. Skalse, N. H. R. Howe, D. Krasheninnikov & D. Krueger (2022). *Defining and Characterizing Reward Hacking*. NeurIPS 2022 (`arXiv:2209.13085`).
- R. S. Sutton (2019). *The Bitter Lesson*. Incomplete Ideas Blog, March 13, 2019.
- N. Tishby, F. C. Pereira & W. Bialek (1999). *The Information Bottleneck Method*. 37th Annual Allerton Conference on Communication, Control, and Computing.
- B. Zhu, M. I. Jordan & J. Jiao (2023). *Principled Reinforcement Learning with Human Feedback from Pairwise or K-wise Comparisons*. ICML 2023.
- S. Zhuang & D. Hadfield-Menell (2020). *Consequences of Misaligned AI*. NeurIPS 2020 (`arXiv:2102.03896`).
