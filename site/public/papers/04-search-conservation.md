---
type: working-paper
paper: II
title: The Two-Stroke External-Bit Conservation Law for Prompt-Guided AI Loops
summary: Standalone Working Paper II Markdown companion to 04-search-conservation.tex/.pdf and SearchConservation.lean (pinned Lean v4.36.0, 16 audited public theorems/corollaries/witnesses + 14 helpers, strictly constructive axioms [propext, Quot.sound] only). Proves stochastic Blackwell/MAP DPI, the Master Two-Stroke Channel-Menu ceiling Pr(hit) <= min(1, KC/r) invariant under T-round closed diagnostic verifier loops, exact constructive sharpness at every (r, K, C), and the exponential Verifiable-Inner-Loop Separation.
tags: [proof, working-paper, two-stroke, dpi, channel-capacity, pareto-menu, verifiable-search, riemann-hypothesis, lean4]
created: 2026-12-05
updated: 2026-12-05
---

# The Two-Stroke External-Bit Conservation Law for Prompt-Guided AI Loops

*Working Paper II in our three-paper independent series (see [`README.md`](https://github.com/futurepaul/betterness/blob/main/papers/README.md)). Companion note to [`04-search-conservation.tex`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/04-search-conservation.tex) / [`04-search-conservation.pdf`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/04-search-conservation.pdf) and [`SearchConservation.lean`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/SearchConservation.lean) (pinned to `leanprover/lean4:v4.36.0`).*

> **Author’s Note:** We believe this unified Two-Stroke Channel–Menu conservation law and its sharp mathematical separation between fixed-target verifiable search and open external-value loops may be a useful unifying formulation. That said, I am not a professional mathematician or AI researcher. Every Lean 4 theorem and axiom check is included here so you can check our work yourself and let us know what we missed.

---

## 1. Scope, Independence, and Setup

**Independence statement:** This working paper is completely self-contained. All four theorems and concrete separation witnesses are proved from scratch inside [`SearchConservation.lean`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/SearchConservation.lean) with zero external imports and zero dependency on Working Paper I ([`03-srsi-grsi-pareto.md`](https://github.com/futurepaul/betterness/blob/main/papers/01-srsi-grsi-pareto/03-srsi-grsi-pareto.md)) or Working Paper III ([`05-alignment-as-distortion.md`](https://github.com/futurepaul/betterness/blob/main/papers/03-alignment-as-distortion/05-alignment-as-distortion.md)).

**Setup (exact finite discrete model):**
- Finite candidate library $\mathrm{Fin}(N)$, finite internal AI state space $\mathrm{Fin}(B)$ (pretrained weights, corpus, prior logs), and internal randomness $s \in \mathrm{Fin}(S)$.
- $r$ **pairwise disjoint** hidden external target predicates $\mathrm{Target} : \mathrm{Fin}(r) \times \mathrm{Fin}(N) \to \mathrm{Prop}$ (`DisjointTargets`): $\mathrm{Target}(j_1, t) \land \mathrm{Target}(j_2, t) \implies j_1 = j_2$.
- Unnormalized integer joint weights $w : \mathrm{Fin}(B) \times \mathrm{Fin}(r) \to \mathbb{N}$ over internal state $z \in \mathrm{Fin}(B)$ and hidden target $j \in \mathrm{Fin}(r)$ (cross-multiplied exact integer inequalities avoid floating-point rounding and verify constructively).
- **Two-stroke loop:**
  - *Outer loop:* an external prompt encoder $\mathrm{ext} : \mathrm{Fin}(S) \times \mathrm{Fin}(B) \times \mathrm{Fin}(r) \to \mathrm{Fin}(K)$ transmitting at most $\log_2 K$ external bits (allowed to be omniscient over $(s, z, j)$).
  - *Closed inner loop:* runs $T \in \mathbb{N}$ adaptive rounds (`runInteractiveLoop`) of dialogue over arbitrary internal state type $\mathrm{State}$ and arbitrary diagnostic feedback type $\mathrm{Diag}$ (Lean tactic states, compiler traces, execution benchmarks, self-critique transcripts) with a closed oracle $\mathcal{O}_s(z, x) \in \mathrm{Diag}$ that **never reads $j$**, before emitting a shortlist / Pareto menu of at most $C$ candidates $\mathrm{menu}(s, z, m, \cdot) : \mathrm{Fin}(C) \to \mathrm{Fin}(N)$.

---

## 2. Core Results

### Theorem 1 — Stochastic & Deterministic Blackwell/MAP Data-Processing Inequality
- **Stochastic Markov garbling (`markov_garbling_dpi`):** For any integer Markov transition kernel $P : \mathrm{Fin}(B) \times \mathrm{Fin}(Y) \to \mathbb{N}$ with constant row sum $\sum_y P(z, y) = D$ (representing $\Pr(Y = y \mid Z = z) = P(z, y)/D$, independent of hidden target $j$),
  $$\sum_{y \in \mathrm{Fin}(Y)} \max_{j \in \mathrm{Fin}(r)} \left(\sum_{z \in \mathrm{Fin}(B)} P(z, y)\, w(z, j)\right) \;\le\; D \sum_{z \in \mathrm{Fin}(B)} \max_{j \in \mathrm{Fin}(r)} w(z, j).$$
- **Deterministic compression (`deterministic_garbling_dpi`):** Specializing to $D = 1$ proves no deterministic summarization or closed post-processing map $g : \mathrm{Fin}(B) \to \mathrm{Fin}(Y)$ can increase Bayes-optimal (MAP) exact-hit weight. *(Discrete MAP analogue of Shannon’s DPI [Cover & Thomas, 2006] and Levin’s conservation of algorithmic mutual information [Levin, 1974].)*

### Theorem 2 — Master Two-Stroke External-Bit Conservation Law
Writing $\mathrm{Hit}(w) := \sum_{s,z,j} \mathbf{1}[\exists i \in \mathrm{Fin}(C),\; \mathrm{Target}(j,\, \mathrm{menu}(s, z, \mathrm{ext}(s, z, j), i))]\, w(z, j)$:
1. **General prior ceiling (`two_stroke_channel_menu_ceiling`, `two_stroke_hit_le_total`):**
   $$\mathrm{Hit}(w) \;\le\; \min\!\left(S \sum_{z,j} w(z, j),\;\; S \cdot K \cdot C \sum_{z \in \mathrm{Fin}(B)} \max_{j \in \mathrm{Fin}(r)} w(z, j)\right).$$
2. **Uniform residual-preference ceiling (`two_stroke_uniform_ceiling`):** Whenever all $r$ external targets carry equal residual weight $w(z, j) = w_0(z)$ given internal state $z$,
   $$r \cdot \mathrm{Hit}(w_0) \;\le\; K \cdot C \cdot \mathrm{Total}(w_0) \qquad\Longrightarrow\qquad \Pr(\mathrm{hit}) \;\le\; \min\!\left(1,\; \frac{K \cdot C}{r}\right)$$
   whenever $r \ge 1$, $S \ge 1$, and $\sum_z w_0(z) > 0$.
3. **Invariance under rich $T$-round closed-verifier loops (`interactive_loop_channel_ceiling`, `interactive_loop_uniform_ceiling`):** Running arbitrarily many adaptive rounds $T \in \mathbb{N}$ with any closed diagnostic oracle $\mathcal{O}_s(z, x) \in \mathrm{Diag}$ independent of $j$ obeys the **exact same** ceilings identically.
4. **Universal covering & blind-search corollaries:**
   - *Prompt–corridor bit budget (`prompt_corridor_covering_bound`):* If $K$ prompts define corridors of size $\le C$ covering every $t \in \mathrm{Fin}(N)$, then $N \le K \cdot C$ ($\log_2 K + \log_2 C \ge \log_2 N$). Concrete impossibility witness `concrete_prompt_budget_insufficient`: $K = 500$ prompts of corridor size $C \le 1{,}000$ cannot cover $N = 1{,}000{,}000$ targets.
   - *Non-adaptive blind search (`blind_search_k_queries_ceiling`):* Specializing to $B = S = K = 1, r = N$ proves any fixed $C$-query list hits at most $C$ targets out of $N$.

**Direct reading of Theorem 2:**
- *Closed autonomous loop ($K = 1, C = 1$):* Exact-hit ceiling is $\le 1/r$ regardless of $T$, self-prompting, or rich closed-verifier diagnostics.
- *Outer-loop steering ($K = 2^b, C = 1$):* Each extra human prompt bit **at most doubles** the exact-hit ceiling, reaching $100\%$ only once $b \ge \log_2 r$.
- *Pareto-menu deferral ($K = 1, C > 1$):* Presenting a $C$-option menu raises the ceiling by at most $C\times$—deferring a $\log_2 C$-bit choice back to the human outer loop.

**Load-bearing hypotheses (explicit scope):** (i) *disjointness* (overlapping preferences or partial credit allow compromises to satisfy multiple targets); (ii) *residual uniformity* (Equation $\Pr(\mathrm{hit}) \le KC/r$ governs only residual preference uncertainty orthogonal to $z$, while the general bound captures what $z$ already knows); and (iii) *closedness* of $\mathcal{O}$ (any open human/sensor feedback reading $j$ adds to outer-loop capacity $K$).

### Theorem 3 — Constructive Exact Sharpness Across Every $(r, K, C)$
Routed through the **exact same** $(\mathrm{ext}, \mathrm{menu})$ channel interface, whenever $r, K, C \ge 1$ and each $\mathrm{Target}(j)$ is nonempty (witnessed by $\mathrm{rep}(j)$), the explicit encoder–decoder `optExt` ($\lfloor j / C \rfloor$) / `optMenu` ($\mathrm{rep}(m C + i)$) achieves:
1. **Exact saturation (`two_stroke_exact_saturation`):** $\mathrm{Hit}(w_0) = \min(r, K C)\sum_z w_0(z)$, hitting $\Pr(\mathrm{hit}) = \min(1, K C / r)$ to the last integer at every $(r, K, C)$.
2. **Full $100\%$ recovery above capacity (`two_stroke_external_full_hit`):** For *any* joint weight $w(z, j)$, whenever $r \le K C$, deterministic $(\mathrm{ext}^*, \mathrm{menu}^*)$ recovers $100\%$ of total weight.
3. **Covering tightness (`prompt_corridor_tight`):** Contiguous blocks partition $\mathrm{Fin}(K C)$ into $K$ corridors of exact size $C$.

### Theorem 4 — Verifiable-Inner-Loop Separation & the Nov. 2026 RH Case Study
When the target criterion *is* already fixed inside a closed verifier (zero missing external Shannon bits; bottleneck is computational search / $\mathcal{V}$-information [Xu et al., 2020]):
1. **Call-counted set-valued corridor verification (`corridor_scan_verified`):** Given sound-and-complete verifier $V(x) = \mathrm{true} \iff \mathrm{Valid}(x)$ and a prompt-selected list $L \subseteq \mathrm{Corridor}(p)$ with $|L| \le C$ containing at least one valid solution, `scanWithCount` returns $(\mathrm{some}\,x,\, \mathrm{calls})$ with $\mathrm{Valid}(x)$, $\mathrm{Corridor}(p, x)$, and $\mathrm{calls} \le C$.
2. **Exponential speedup of rich closed diagnostics (`binary_search_exact_recovery`):** Over $N = 2^d$ candidates, a closed comparison oracle $\mathcal{O}_{\mathrm{lt}}(m) = \mathrm{true} \iff t^* < m$ lets adaptive binary search recover **every** $t^* \in \mathrm{Fin}(2^d)$ with $100\%$ certainty in **exactly $d = \log_2 N$ calls**.
3. **Concrete separation (`concrete_diagnostic_vs_blind`):** At $d = 20$ ($N = 2^{20} = 1{,}048{,}576$), rich closed diagnostics recover every target in exactly `20` calls, whereas `20` non-adaptive blind queries hit at most `20` of `1,048,576` targets.

**Case Study (Fixed-Target Math vs. External-Value Alignment):**
- *Fixed-target verifiable inner loops* (Erdős problems [Bloom, 2025–2026]; Levent Alpöge & Claude’s Nov. 20, 2026 Lean-verified Riemann Hypothesis proof certified by the Lean FRO & Mathlib Initiative [Alpöge, 2026; Lean FRO, 2026]) operate where the target is already fixed inside Lean’s kernel. Human conceptual framing plus rich tactic-state diagnostics shrink a computational search space into a tractable verified corridor. *(Note: the worst-case covering bound $N \le KC$ says nothing quantitative about a single fixed theorem.)*
- *Open external-value loops* face $r$ mutually incompatible human tradeoff regimes that all pass automated checks equally. Here Theorem 2(2)–(3) bites unconditionally: rich internal diagnostics add zero bits about $j$, and reaching $100\%$ requires at least $\log_2(r/C)$ bits crossing the outer-loop border—which Theorem 3 proves suffice.

---

## 3. Verification Scope

[`SearchConservation.lean`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/SearchConservation.lean) (pinned to `leanprover/lean4:v4.36.0`) compiles with zero warnings under `lean -DwarningAsError=true SearchConservation.lean`, zero external dependencies, zero `sorry`, zero `native_decide`, and zero custom axioms. All **30 public theorems** (14 Section-0 finite-sum/max/count helpers + **16 audited public theorems, corollaries, and concrete witnesses**) depend strictly on the constructive Lean 4 axioms `propext` and `Quot.sound` (verified exhaustively via `#print axioms`; not even `Classical.choice` is used):

| Paper Ref | Lean 4 Declaration | Paper Ref | Lean 4 Declaration |
| :--- | :--- | :--- | :--- |
| Thm. 1 | `markov_garbling_dpi` | Thm. 2(4) | `blind_search_k_queries_ceiling` |
| Thm. 1 | `deterministic_garbling_dpi` | Thm. 3(1) | `two_stroke_exact_saturation` |
| Thm. 2(1) | `two_stroke_channel_menu_ceiling` | Thm. 3(2) | `two_stroke_external_full_hit` |
| Thm. 2(1) | `two_stroke_hit_le_total` | Thm. 3(3) | `prompt_corridor_tight` |
| Thm. 2(2) | `two_stroke_uniform_ceiling` | Thm. 4(1) | `corridor_scan_verified` |
| Thm. 2(3) | `interactive_loop_channel_ceiling` | Thm. 4(2) | `binary_search_exact_recovery` |
| Thm. 2(3) | `interactive_loop_uniform_ceiling` | Witness | `concrete_prompt_budget_insufficient` |
| Thm. 2(4) | `prompt_corridor_covering_bound` | Witness | `concrete_diagnostic_vs_blind` |

**Explicit scope boundary:** [`SearchConservation.lean`](https://github.com/futurepaul/betterness/blob/main/papers/02-search-conservation/SearchConservation.lean) verifies *only* the discrete finite-set algebra in Theorems 1–4 and the two concrete witnesses. Continuous probability, Shannon mutual information, Kolmogorov complexity, $\mathcal{V}$-information, statement misformalization / kernel bugs in real proof assistants, and empirical interpretations of 2026 AI systems rest on their published sources and analytical arguments, not on Lean.

---

## 4. References

- L. Alpöge (Nov. 20, 2026). *Personal remarks on the Lean 4 formalization of the Riemann Hypothesis and Generalized Riemann Hypothesis (with Claude)* (`https://alpo.ge/remark.pdf`).
- T. F. Bloom (2025–2026). *Erdős Problems* (`https://www.erdosproblems.com/`).
- T. M. Cover & J. A. Thomas (2006). *Elements of Information Theory*, 2nd ed., Wiley-Interscience.
- Lean FRO & Mathlib Community (Nov. 21, 2026). *Joint certification of the Lean 4 Riemann Hypothesis formalization*.
- L. A. Levin (1974). *Laws of information conservation (nongrowth) and aspects of the foundation of probability theory*. Problems of Information Transmission, 10(3):206–210.
- Y. Xu, S. Zhao, J. Song, R. Stewart & S. Ermon (2020). *A theory of usable information under computational constraints*. ICLR 2020 (`arXiv:2002.10689`).
- S. Zhuang & D. Hadfield-Menell (2020). *Consequences of misaligned AI*. NeurIPS 2020, 33:15763–15773 (`arXiv:2102.03896`).
