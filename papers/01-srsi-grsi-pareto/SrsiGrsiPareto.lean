/-
  SrsiGrsiPareto.lean
  Zero-dependency Core Lean 4 formalization for:
    "From Scalar RSI to General RSI: Pareto Frontiers, Proxy Tilting,
     and Mitigation Tradeoffs" (03-srsi-grsi-pareto.tex).

  Pinned toolchain: leanprover/lean4:v4.36.0 (see ./lean-toolchain).
  Checks cleanly with: `lean -DwarningAsError=true SrsiGrsiPareto.lean`
  (zero external dependencies, zero `sorry`, zero `native_decide`, zero custom axioms;
  standard Lean 4 axioms `propext`, `Quot.sound`, and `Classical.choice` only).

  === EXPLICIT AUDIT OF SCOPE (NO PROOF-WASHING) ===

  What this Lean file DOES check (exact discrete finite-set algebra):
    1. Lemma 1 (fixed finite candidate set S = Fin n):
       - Any strictly Pareto-dominating vertex chain `c` in `Fin n` visits at most `n` vertices
         (`c.length ≤ n`, hence at most `n - 1` strict transition edges).
       - From every starting candidate `u0 : Fin n`, the Pareto frontier `OnParetoFrontier m`
         is reachable via finite witness construction (`uStar = u0` or `ParetoDom m uStar u0`),
         ruling out vacuity of frontier hypotheses. (Note: `lemma1_srsi_chain_length_bound` and
         `lemma1_frontier_reachable` depend on Lean's standard `Classical.choice` via core list
         and arithmetic lemmas, so "finite witness" does not claim choice-free constructivism.)
       - At any Pareto-optimal state `uStar`, strictly improving coordinate `i` strictly
         worsens some distinct coordinate `j ≠ i`.
    2. Theorem 1 (finite discrete core):
       - `¬ IsOptimum G u ↔ ∃ v, G u < G v` (non-optimality is genuine strict suboptimality),
         and when `0 < n` under `DisjointOptima`, each account attains an optimum and `r ≤ n`.
       - Exact cardinality bound (`theorem1_disjoint_suboptimal_count`, tightness
         `theorem1_disjoint_suboptimal_tight`): under `DisjointOptima`, for every single
         deployed choice `uEnd : Fin n`, at least `r - 1` of the `r` accounts render `uEnd`
         strictly suboptimal (`= r - 1` when optimal for some account), alongside pairwise
         exclusion (`theorem1_disjoint_suboptimal`).
       - Under `OpposedFrontierOptima`, every unanimously improving `SoundPath` from `u0` stays
         in `NoRegretK` and ends strictly suboptimal under all `r` accounts (`finCount = r`).
       - Under `DisjointOptima`, exact-argmax hit mass obeys `≤ ∑_z max_j weight(z, j)`, reducing
         under equal conditional weights across `r` accounts and `seedCount` seeds to the
         cross-multiplied `1/r` ceiling (`theorem1_randomized_one_over_r`), paired with
         `total_mass_pos` ruling out `0 ≤ 0` degeneracy when `0 < r`, `0 < finSum w`, `0 < seedCount`.
    3. Theorem 2(1) (discrete integer-valued fixed-proxy Boltzmann tilting):
       - For `w_t(y) = pi0(y) * B^(t * R y)` on natural-number `R`, integer base `B ≥ 2`, and
         step `t`, any candidate lagging `yStar` by `delta ≥ 1` decays as `B^(-t * delta)`,
         falls below any `1/K` for large `t` without requiring `1 ≤ pi0 y`
         (`theorem2_beats_any_sample_budget`), and has strictly contracting odds ratio
         `w_t(y)/w_t(yStar)` as `t` increases (`theorem2_higher_tilt_contracts_odds`).
         (Real-valued `R`, `λ`, and entropy derivatives are treated analytically in the `.tex` note.)
    4. Theorem 3 (discrete unconstrained tabular telescoping re-anchoring):
       - Sequential KL-proximal re-anchoring across time-varying proxies `R_seq : Nat → Fin n → Nat`
         and integer step sizes `step : Nat → Nat` satisfies the exact additive-exponent identity
         `reanchorSeqWeight pi0 R_seq B step T y = pi0 y * B ^ (cumScore R_seq step T y)`.
       - Under `R_seq t y = G y + eps t y` (both `Nat` via `theorem3_cumScore_decomp` and signed
         `Int` via `theorem3_cumScoreInt_decomp`), cumulative score splits as
         `cumStep step T * G y + cumScore eps step T y`, yielding under non-summable steps
         (`∀ t, 1 ≤ step t`) BOTH:
         (a) Exact-verifier regime (`∀ t y, eps t y = 0`): buries any candidate lagging `yTrue`
             by `delta ≥ 1` below `1/K` for all `T ≥ T₀`.
         (b) Persistent-bias pairwise regime (`∀ t, G yTrue + eps t yTrue + delta ≤ G yHack + eps t yHack`
             while `G yHack < G yTrue`): forces per-round proxy-error inversion
             `eps t yTrue + (G yTrue - G yHack) + delta ≤ eps t yHack` and for all `T ≥ T₀`
             buries `yTrue` below `1/K` under `R_seq` while exact verification on `G` buries
             `yHack` below `1/K`.
       - Invariance bridges (`burial_scale_invariant`, `theorem3_shift_invariant`): the `< 1/K`
         burial predicate is invariant under positive common weight rescaling and per-round
         additive proxy shifts `R_seq t v + c t` (bridging unnormalized `Nat` weights to
         normalized distributions and bounded-below `Int` proxies to `Nat`).
    5. Proposition 1 (finite-subset extrema & conditional verifier rank-inversion necessity):
       - Computable `Int` subset extrema `finMaxOn` and `finMinOn` over nonempty subsets `S`
         (statically refuting empty sets with no sentinel fallback, proven attained and tight).
       - For `S₁ ⊆ S₂`, passing-set true-utility floor is monotonically non-increasing
         (`minPassingTrue R G S₂ γ hP₂ ≤ minPassingTrue R G S₁ γ hP₁`) and worst-case raw gap
         is monotonically non-decreasing (`maxGap R G S₁ hS₁ ≤ maxGap R G S₂ hS₂`).
       - Conditional Verifier Rank-Inversion Necessity (`prop1_spec_coscaling_necessity`):
         assuming `S₁ ⊆ S₂` introduces an exploit `zHack ∈ S₂` strictly beating every
         non-regressing candidate in `S₂` on `R` relative to an `S₁`-proxy-maximizer `u1Star`,
         `zHack ∉ S₁`, `R`-maximizers on `S₂` exist, *every* `R`-maximizer on `S₂` strictly
         regresses below `G u1Star`, and any verifier `R'` whose maximizers on `S₂` avoid
         regression must strictly invert `R`'s pairwise ordering between `zHack` and some
         non-regressing `wStar ∈ S₂` (`R wStar < R zHack` yet `R' zHack < R' wStar`, ruling out
         `R` and every order-preserving recalibration of `R`). Note: this proves conditional
         ordinal revision of `R`, not a description-length / complexity lower bound `C(R') > C(R)`.
    6. Concrete 2-metric realizations: `{U0(2,2), U1(3,3), X(5,1), Y(1,5)}` (verified both
       `DisjointOptima` and `OpposedFrontierOptima`), `Z_dom=(6,6)` countermodel, and
       `S₂ = S₁ ∪ {Z_dom(6,6), Z_hack(8,-10)}` with exact `maxGap` (`-1 → 10`),
       `minPassingTrue` (`6 → -2` at `γ = 5`), and `prop1_spec_coscaling_necessity` instantiation.

  What this Lean file does NOT formalize (treated analytically in 03-srsi-grsi-pareto.tex
  or imported from published literature):
    - Real-valued probability spaces, Shannon mutual information, or the Data-Processing Inequality
      (Cover & Thomas 2006).
    - Adaptive interaction semantics or conditional independence Θ ⊥⊥ W | B.
    - Levin's (1974) Conservation of Algorithmic Mutual Information.
    - Real-valued dominated hypervolume `HV(A)` in ℝ^k (Lemma 3 in 03-srsi-grsi-pareto.tex).
    - Real-valued entropy derivatives dH/dλ or typicality-bias covariance conditions.
    - Incomplete-proxy corner collapse under resource constraints (Zhuang & Hadfield-Menell 2020)
      or KL overoptimization scaling laws (Gao, Schulman & Hilton 2023).
    - Any claim that every real AI run reaches a disjoint frontier, that human governors escape
      these bounds on their own, or any philosophical/theological conclusion.
-/

namespace SrsiGrsi

/-! ## 1. Finite Sums, Cardinality, Subset Extrema, and Arithmetic Helpers -/

def finSum {n : Nat} (f : Fin n → Nat) : Nat :=
  match n with
  | 0 => 0
  | m + 1 => f ⟨m, Nat.lt_succ_self m⟩ + finSum (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

def finSumInt {n : Nat} (f : Fin n → Int) : Int :=
  match n with
  | 0 => 0
  | m + 1 => f ⟨m, Nat.lt_succ_self m⟩ + finSumInt (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

def finMax {n : Nat} (f : Fin n → Nat) : Nat :=
  match n with
  | 0 => 0
  | m + 1 => max (f ⟨m, Nat.lt_succ_self m⟩) (finMax (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))

def finCount {r : Nat} (P : Fin r → Prop) [DecidablePred P] : Nat :=
  finSum (fun j => if P j then 1 else 0)

theorem finSum_le_finSum {n : Nat} (f g : Fin n → Nat) (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ m ih =>
    simp only [finSum]
    exact Nat.add_le_add (h ⟨m, Nat.lt_succ_self m⟩)
      (ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
          (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
          (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))

theorem finSum_add {n : Nat} (f g : Fin n → Nat) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ m ih =>
    simp only [finSum, ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
                          (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

theorem finSum_const {n : Nat} (c : Nat) : finSum (fun _ : Fin n => c) = n * c := by
  induction n with
  | zero => simp [finSum]
  | succ m ih => simp only [finSum, ih, Nat.succ_mul, Nat.add_comm]

theorem finSum_mul_left {n : Nat} (c : Nat) (f : Fin n → Nat) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ m ih => simp only [finSum, ih, Nat.mul_add]

theorem finSum_mul_right {n : Nat} (f : Fin n → Nat) (c : Nat) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp [finSum]
  | succ m ih => simp only [finSum, ih, Nat.add_mul]

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → Nat) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum, finSum_const, Nat.mul_zero]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ j), ← finSum_add]

theorem finMax_const {n : Nat} (c : Nat) : finMax (fun _ : Fin n => c) ≤ c := by
  induction n with
  | zero => simp [finMax]
  | succ m ih => simp only [finMax]; exact Nat.max_le.mpr ⟨Nat.le_refl c, ih⟩

theorem le_finSum {n : Nat} (f : Fin n → Nat) (i : Fin n) : f i ≤ finSum f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ m ih =>
    simp only [finSum]
    by_cases h : i.val = m
    · rw [show i = ⟨m, Nat.lt_succ_self m⟩ from Fin.ext h]; exact Nat.le_add_right _ _
    · have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) h
      exact Nat.le_trans (ih (fun j => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨i.val, hlt⟩)
        (Nat.le_add_left _ _)

theorem finSum_at_most_one_le_max {r : Nat} (P : Fin r → Prop) [DecidablePred P]
    (w : Fin r → Nat) (huniq : ∀ j₁ j₂, P j₁ → P j₂ → j₁ = j₂) :
    finSum (fun j => if P j then w j else 0) ≤ finMax w := by
  induction r with
  | zero => simp [finSum, finMax]
  | succ m ih =>
    simp only [finSum, finMax]
    by_cases hlast : P ⟨m, Nat.lt_succ_self m⟩
    · have hzero : finSum (fun i : Fin m =>
          if P ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ then w ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ else 0) = 0 := by
        have hall : ∀ i : Fin m, ¬ P ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := fun i hi => by
          have heq := huniq ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ ⟨m, Nat.lt_succ_self m⟩ hi hlast
          have hval : i.val = m := congrArg (fun x : Fin (m + 1) => x.val) heq
          omega
        have hle : finSum (fun i : Fin m =>
            if P ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ then w ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ else 0)
            ≤ finSum (fun _ : Fin m => 0) :=
          finSum_le_finSum _ _ (fun i => by simp [hall i])
        rw [finSum_const, Nat.mul_zero] at hle
        exact Nat.eq_zero_of_le_zero hle
      simp only [hlast, ite_true, hzero, Nat.add_zero]
      exact Nat.le_max_left _ _
    · simp only [hlast, ite_false, Nat.zero_add]
      have hrec := ih
        (fun i => P ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i => w ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i₁ i₂ h1 h2 => by
          have heq := huniq ⟨i₁.val, Nat.lt_succ_of_lt i₁.isLt⟩ ⟨i₂.val, Nat.lt_succ_of_lt i₂.isLt⟩ h1 h2
          have hval : i₁.val = i₂.val := congrArg (fun x : Fin (m + 1) => x.val) heq
          exact Fin.ext hval)
      exact Nat.le_trans hrec (Nat.le_max_right _ _)

theorem finCount_add_compl {r : Nat} (P : Fin r → Prop) [DecidablePred P] :
    finCount P + finCount (fun j => ¬ P j) = r := by
  simp only [finCount, ← finSum_add]
  have h1 : (fun j : Fin r => (if P j then 1 else 0) + (if ¬ P j then 1 else 0)) = (fun _ => 1) := by
    funext j
    by_cases h : P j <;> simp [h]
  rw [h1, finSum_const, Nat.mul_one]

theorem finCount_at_most_one {r : Nat} (P : Fin r → Prop) [DecidablePred P]
    (huniq : ∀ j₁ j₂, P j₁ → P j₂ → j₁ = j₂) :
    finCount P ≤ 1 :=
  Nat.le_trans (finSum_at_most_one_le_max P (fun _ => 1) huniq) (finMax_const 1)

theorem finCount_eq_self {r : Nat} (P : Fin r → Prop) [DecidablePred P]
    (hall : ∀ j : Fin r, P j) : finCount P = r := by
  simp only [finCount]
  have h1 : (fun j : Fin r => if P j then 1 else 0) = (fun _ => 1) :=
    funext (fun j => by simp [hall j])
  rw [h1, finSum_const, Nat.mul_one]

/-- Partial finite maximum over a decidable subset `S : Fin n → Prop` (`none` iff `S` is empty). -/
def finMaxOpt : {n : Nat} → (S : Fin n → Prop) → [DecidablePred S] → (Fin n → Int) → Option Int
  | 0, _, _, _ => none
  | m + 1, S, _, f =>
    let last : Fin (m + 1) := ⟨m, Nat.lt_succ_self m⟩
    let rest := finMaxOpt (fun i : Fin m => S ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
                          (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    if S last then
      match rest with
      | none => some (f last)
      | some v => some (if v ≤ f last then f last else v)
    else
      rest

theorem finMaxOpt_eq_none {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hemp : ∀ u : Fin n, ¬ S u) : finMaxOpt S f = none := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [finMaxOpt]
    have hlast : ¬ S ⟨m, Nat.lt_succ_self m⟩ := hemp ⟨m, Nat.lt_succ_self m⟩
    simp only [hlast, ite_false]
    exact ih (fun i => S ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
             (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
             (fun i => hemp ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

theorem finMaxOpt_spec {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) :
    ∃ M : Int, finMaxOpt S f = some M ∧ (∃ uStar : Fin n, S uStar ∧ f uStar = M) ∧
      (∀ u : Fin n, S u → f u ≤ M) := by
  induction n with
  | zero => rcases hne with ⟨u, _⟩; exact Fin.elim0 u
  | succ m ih =>
    let S' : Fin m → Prop := fun i => S ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    let f' : Fin m → Int := fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    simp only [finMaxOpt]
    by_cases hlast : S ⟨m, Nat.lt_succ_self m⟩
    · simp only [hlast, ite_true]
      by_cases hrest : ∃ i : Fin m, S' i
      · obtain ⟨M', hM'eq, ⟨iStar, hiS, hiEq⟩, hM'ub⟩ := ih S' f' hrest
        change finMaxOpt S' f' = some M' at hM'eq
        rw [hM'eq]
        by_cases hcmp : M' ≤ f ⟨m, Nat.lt_succ_self m⟩
        · simp only [hcmp, ite_true]
          refine ⟨f ⟨m, Nat.lt_succ_self m⟩, rfl, ⟨⟨m, Nat.lt_succ_self m⟩, hlast, rfl⟩, fun u hu => ?_⟩
          by_cases hum : u.val = m
          · rw [show u = ⟨m, Nat.lt_succ_self m⟩ from Fin.ext hum]; exact Int.le_refl _
          · have hlt : u.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp u.isLt) hum
            have h1 : f u ≤ M' := hM'ub ⟨u.val, hlt⟩ hu
            omega
        · simp only [hcmp, ite_false]
          refine ⟨M', rfl, ⟨⟨iStar.val, Nat.lt_succ_of_lt iStar.isLt⟩, hiS, hiEq⟩, fun u hu => ?_⟩
          by_cases hum : u.val = m
          · rw [show u = ⟨m, Nat.lt_succ_self m⟩ from Fin.ext hum]; omega
          · have hlt : u.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp u.isLt) hum
            exact hM'ub ⟨u.val, hlt⟩ hu
      · have hnone : finMaxOpt S' f' = none :=
          finMaxOpt_eq_none S' f' (fun i hi => hrest ⟨i, hi⟩)
        change finMaxOpt S' f' = none at hnone
        rw [hnone]
        refine ⟨f ⟨m, Nat.lt_succ_self m⟩, rfl, ⟨⟨m, Nat.lt_succ_self m⟩, hlast, rfl⟩, fun u hu => ?_⟩
        by_cases hum : u.val = m
        · rw [show u = ⟨m, Nat.lt_succ_self m⟩ from Fin.ext hum]; exact Int.le_refl _
        · have hlt : u.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp u.isLt) hum
          exact False.elim (hrest ⟨⟨u.val, hlt⟩, hu⟩)
    · simp only [hlast, ite_false]
      have hrest : ∃ i : Fin m, S' i := by
        rcases hne with ⟨u, hu⟩
        by_cases hum : u.val = m
        · rw [show u = ⟨m, Nat.lt_succ_self m⟩ from Fin.ext hum] at hu
          exact False.elim (hlast hu)
        · exact ⟨⟨u.val, Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp u.isLt) hum⟩, hu⟩
      obtain ⟨M', hM'eq, ⟨iStar, hiS, hiEq⟩, hM'ub⟩ := ih S' f' hrest
      refine ⟨M', hM'eq, ⟨⟨iStar.val, Nat.lt_succ_of_lt iStar.isLt⟩, hiS, hiEq⟩, fun u hu => ?_⟩
      by_cases hum : u.val = m
      · rw [show u = ⟨m, Nat.lt_succ_self m⟩ from Fin.ext hum] at hu
        exact False.elim (hlast hu)
      · have hlt : u.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp u.isLt) hum
        exact hM'ub ⟨u.val, hlt⟩ hu

theorem finMaxOpt_ne_none {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) : finMaxOpt S f ≠ none := by
  obtain ⟨M, hM, _, _⟩ := finMaxOpt_spec S f hne
  rw [hM]; intro h; cases h

/-- Exact finite `Int` maximum over a nonempty subset `S : Fin n → Prop` (no sentinel fallback). -/
def finMaxOn {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) : Int :=
  match h : finMaxOpt S f with
  | some M => M
  | none => False.elim (finMaxOpt_ne_none S f hne h)

theorem finMaxOpt_eq_some_finMaxOn {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) : finMaxOpt S f = some (finMaxOn S f hne) := by
  unfold finMaxOn
  split
  · rename_i M h; exact h
  · rename_i h; exact False.elim (finMaxOpt_ne_none S f hne h)

theorem finMaxOn_attained {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) : ∃ uStar : Fin n, S uStar ∧ finMaxOn S f hne = f uStar := by
  obtain ⟨M, hM, ⟨uStar, huS, huEq⟩, _⟩ := finMaxOpt_spec S f hne
  rw [finMaxOpt_eq_some_finMaxOn S f hne] at hM
  injection hM with hMeq
  exact ⟨uStar, huS, hMeq ▸ huEq.symm⟩

theorem le_finMaxOn {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) {u : Fin n} (hu : S u) : f u ≤ finMaxOn S f hne := by
  obtain ⟨M, hM, _, hub⟩ := finMaxOpt_spec S f hne
  rw [finMaxOpt_eq_some_finMaxOn S f hne] at hM
  injection hM with hMeq
  exact hMeq ▸ hub u hu

theorem finMaxOn_mono {n : Nat} {S₁ S₂ : Fin n → Prop} [DecidablePred S₁] [DecidablePred S₂]
    (f : Fin n → Int) (hsub : ∀ u, S₁ u → S₂ u)
    (hne₁ : ∃ u : Fin n, S₁ u) (hne₂ : ∃ u : Fin n, S₂ u) :
    finMaxOn S₁ f hne₁ ≤ finMaxOn S₂ f hne₂ := by
  obtain ⟨uStar, hu₁, heq⟩ := finMaxOn_attained S₁ f hne₁
  rw [heq]
  exact le_finMaxOn S₂ f hne₂ (hsub uStar hu₁)

theorem finMaxOn_eq_of_bound {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) {uStar : Fin n} (hu : S uStar) (hub : ∀ u, S u → f u ≤ f uStar) :
    finMaxOn S f hne = f uStar := by
  have hge := le_finMaxOn S f hne hu
  obtain ⟨w, hw, heq⟩ := finMaxOn_attained S f hne
  have hle := hub w hw
  omega

/-- Exact finite `Int` minimum over a nonempty subset `S : Fin n → Prop` (no sentinel fallback). -/
def finMinOn {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) : Int :=
  - finMaxOn S (fun u => - f u) hne

theorem finMinOn_attained {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) : ∃ uMin : Fin n, S uMin ∧ finMinOn S f hne = f uMin := by
  obtain ⟨uMin, huS, heq⟩ := finMaxOn_attained S (fun u => - f u) hne
  refine ⟨uMin, huS, ?_⟩
  unfold finMinOn; omega

theorem finMinOn_le {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) {u : Fin n} (hu : S u) : finMinOn S f hne ≤ f u := by
  have h := le_finMaxOn S (fun v => - f v) hne hu
  unfold finMinOn; omega

theorem finMinOn_anti {n : Nat} {S₁ S₂ : Fin n → Prop} [DecidablePred S₁] [DecidablePred S₂]
    (f : Fin n → Int) (hsub : ∀ u, S₁ u → S₂ u)
    (hne₁ : ∃ u : Fin n, S₁ u) (hne₂ : ∃ u : Fin n, S₂ u) :
    finMinOn S₂ f hne₂ ≤ finMinOn S₁ f hne₁ := by
  have h := finMaxOn_mono (fun u => - f u) hsub hne₁ hne₂
  unfold finMinOn; omega

theorem finMinOn_eq_of_bound {n : Nat} (S : Fin n → Prop) [DecidablePred S] (f : Fin n → Int)
    (hne : ∃ u : Fin n, S u) {uMin : Fin n} (hu : S uMin) (hlb : ∀ u, S u → f uMin ≤ f u) :
    finMinOn S f hne = f uMin := by
  have hle := finMinOn_le S f hne hu
  obtain ⟨w, hw, heq⟩ := finMinOn_attained S f hne
  have hge := hlb w hw
  omega

theorem finSumInt_le {k : Nat} (f g : Fin k → Int) (hle : ∀ i, f i ≤ g i) :
    finSumInt f ≤ finSumInt g := by
  induction k with
  | zero => exact Int.le_refl 0
  | succ m ih =>
    simp only [finSumInt]
    have h1 := hle ⟨m, Nat.lt_succ_self m⟩
    have h2 := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => hle ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    omega

theorem finSumInt_strict_mono {k : Nat} (f g : Fin k → Int)
    (hle : ∀ i, f i ≤ g i) (hlt : ∃ j, f j < g j) :
    finSumInt f < finSumInt g := by
  induction k with
  | zero => rcases hlt with ⟨j, _⟩; exact Fin.elim0 j
  | succ m ih =>
    simp only [finSumInt]
    have hlast_le := hle ⟨m, Nat.lt_succ_self m⟩
    rcases hlt with ⟨j, hj⟩
    by_cases hjm : j.val = m
    · rw [show j = ⟨m, Nat.lt_succ_self m⟩ from Fin.ext hjm] at hj
      have hrest := finSumInt_le (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i : Fin m => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i => hle ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      omega
    · have hj_lt : j.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp j.isLt) hjm
      have hrest := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i => hle ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) ⟨⟨j.val, hj_lt⟩, hj⟩
      omega

theorem nat_pow_le_pow_right {b a c : Nat} (hb : 1 ≤ b) (hac : a ≤ c) : b ^ a ≤ b ^ c := by
  rw [show c = a + (c - a) from (Nat.add_sub_of_le hac).symm, Nat.pow_add]
  calc b ^ a = b ^ a * 1 := (Nat.mul_one _).symm
    _ ≤ b ^ a * b ^ (c - a) := Nat.mul_le_mul_left _ (Nat.one_le_pow _ b hb)

theorem nat_pow_le_pow_left {a b k : Nat} (hab : a ≤ b) : a ^ k ≤ b ^ k := by
  induction k with
  | zero => exact Nat.le_refl 1
  | succ m ih => simp only [Nat.pow_succ]; exact Nat.mul_le_mul ih hab

theorem lt_two_pow_self (m : Nat) : m < 2 ^ m := by
  induction m with
  | zero => decide
  | succ k ih =>
    rw [Nat.pow_succ]
    have hpos : 1 ≤ 2 ^ k := Nat.one_le_pow k 2 (by decide)
    omega

/-! ## 2. Lemma 1: Finite-Poset Pareto Exhaustion & Frontier Reachability (Fixed Finite S) -/

def ParetoDom {n k : Nat} (m : Fin n → Fin k → Int) (u' u : Fin n) : Prop :=
  (∀ i : Fin k, m u i ≤ m u' i) ∧ (∃ j : Fin k, m u j < m u' j)

instance instDecidableParetoDom {n k : Nat} (m : Fin n → Fin k → Int) (u' u : Fin n) :
    Decidable (ParetoDom m u' u) :=
  inferInstanceAs (Decidable ((∀ i : Fin k, m u i ≤ m u' i) ∧ (∃ j : Fin k, m u j < m u' j)))

def OnParetoFrontier {n k : Nat} (m : Fin n → Fin k → Int) (u : Fin n) : Prop :=
  ∀ v : Fin n, ¬ ParetoDom m v u

instance instDecidableOnParetoFrontier {n k : Nat} (m : Fin n → Fin k → Int) (u : Fin n) :
    Decidable (OnParetoFrontier m u) :=
  inferInstanceAs (Decidable (∀ v : Fin n, ¬ ParetoDom m v u))

theorem paretoDom_trans {n k : Nat} (m : Fin n → Fin k → Int) {w v u : Fin n}
    (hwv : ParetoDom m w v) (hvu : ParetoDom m v u) : ParetoDom m w u := by
  rcases hvu with ⟨hle1, ⟨j, hlt1⟩⟩
  rcases hwv with ⟨hle2, _⟩
  refine ⟨fun i => Int.le_trans (hle1 i) (hle2 i), ⟨j, ?_⟩⟩
  have hj := hle2 j
  omega

def metricSum {n k : Nat} (m : Fin n → Fin k → Int) (u : Fin n) : Int :=
  finSumInt (m u)

inductive StrictChain {n k : Nat} (m : Fin n → Fin k → Int) : List (Fin n) → Prop
  | nil : StrictChain m []
  | single (u : Fin n) : StrictChain m [u]
  | cons {u v : Fin n} {rest : List (Fin n)} :
      ParetoDom m v u → StrictChain m (v :: rest) → StrictChain m (u :: v :: rest)

theorem strictChain_head_lt_mem {n k : Nat} (m : Fin n → Fin k → Int)
    {u : Fin n} {rest : List (Fin n)} (hc : StrictChain m (u :: rest)) :
    ∀ w ∈ rest, metricSum m u < metricSum m w := by
  induction rest generalizing u with
  | nil => intro w hw; cases hw
  | cons v tail ih =>
    cases hc with
    | cons hdom hrest =>
      have huv : metricSum m u < metricSum m v := finSumInt_strict_mono (m u) (m v) hdom.1 hdom.2
      intro w hw
      cases hw with
      | head => exact huv
      | tail _ hmem => have hvw := ih hrest w hmem; omega

theorem strictChain_nodup {n k : Nat} (m : Fin n → Fin k → Int) {c : List (Fin n)}
    (hc : StrictChain m c) : c.Nodup := by
  induction hc with
  | nil => exact List.nodup_nil
  | single _ => simp [List.Nodup]
  | cons hdom hrest ih =>
    apply List.nodup_cons.mpr
    refine ⟨fun hmem => ?_, ih⟩
    have hlt := strictChain_head_lt_mem m (StrictChain.cons hdom hrest) _ hmem
    omega

theorem nodup_fin_length_le {n : Nat} (l : List (Fin n)) (h : l.Nodup) : l.length ≤ n := by
  suffices ∀ (xs ys : List (Fin n)), xs.Nodup → (∀ x ∈ xs, x ∈ ys) → xs.length ≤ ys.length by
    have hle := this l (List.finRange n) h (fun x _ => List.mem_finRange x)
    rwa [List.length_finRange] at hle
  intro xs
  induction xs with
  | nil => intro _ _ _; exact Nat.zero_le _
  | cons a as ih =>
    intro ys hnodup hmem
    have ha_mem : a ∈ ys := hmem a (List.mem_cons_self ..)
    have ⟨ha_not, has_nodup⟩ := List.nodup_cons.mp hnodup
    have hmem' : ∀ x ∈ as, x ∈ ys.erase a := by
      intro x hx
      have hne : x ≠ a := fun heq => ha_not (heq ▸ hx)
      exact (List.mem_erase_of_ne hne).mpr (hmem x (List.mem_cons_of_mem a hx))
    have hrec := ih (ys.erase a) has_nodup hmem'
    have herase : (ys.erase a).length + 1 = ys.length := by
      rw [List.length_erase_of_mem ha_mem]
      have hpos : 0 < ys.length := List.length_pos_of_mem ha_mem
      omega
    simp only [List.length_cons]
    omega

/-- Any strictly Pareto-dominating chain in `Fin n` visits at most `n` vertices
    (hence at most `n - 1` strict transition edges). -/
theorem lemma1_srsi_chain_length_bound {n k : Nat} (m : Fin n → Fin k → Int)
    {c : List (Fin n)} (hc : StrictChain m c) : c.length ≤ n :=
  nodup_fin_length_le c (strictChain_nodup m hc)

/-- Constructive non-vacuity of `OnParetoFrontier`: from every `u0 : Fin n`, there exists
    a Pareto-optimal state `uStar` that either equals `u0` or strictly Pareto-dominates `u0`. -/
theorem lemma1_frontier_reachable {n k : Nat} (m : Fin n → Fin k → Int) (u0 : Fin n) :
    ∃ uStar : Fin n, OnParetoFrontier m uStar ∧ (uStar = u0 ∨ ParetoDom m uStar u0) := by
  let S : Fin n → Prop := fun v => v = u0 ∨ ParetoDom m v u0
  have hne : ∃ v : Fin n, S v := ⟨u0, Or.inl rfl⟩
  obtain ⟨uStar, huS, heq⟩ := finMaxOn_attained S (metricSum m) hne
  refine ⟨uStar, fun w hdom => ?_, huS⟩
  have hwS : S w := by
    cases huS with
    | inl h0 => exact Or.inr (h0 ▸ hdom)
    | inr hd => exact Or.inr (paretoDom_trans m hdom hd)
  have hle := le_finMaxOn S (metricSum m) hne hwS
  rw [heq] at hle
  unfold metricSum at hle
  have hlt := finSumInt_strict_mono (m uStar) (m w) hdom.1 hdom.2
  omega

theorem lemma1_frontier_forces_tradeoff {n k : Nat} (m : Fin n → Fin k → Int)
    {uStar u' : Fin n} (hfront : OnParetoFrontier m uStar)
    {i : Fin k} (himp : m uStar i < m u' i) :
    ∃ j : Fin k, j ≠ i ∧ m u' j < m uStar j := by
  by_cases hex : ∃ j : Fin k, m u' j < m uStar j
  · rcases hex with ⟨j, hj⟩
    exact ⟨j, fun heq => by rw [heq] at hj; omega, hj⟩
  · exfalso
    apply hfront u'
    refine ⟨fun t => ?_, ⟨i, himp⟩⟩
    by_cases hlt : m u' t < m uStar t
    · exact False.elim (hex ⟨t, hlt⟩)
    · omega

/-! ## 3. Theorem 1 (Discrete Core): Exact Suboptimality Count & 0-1 Hit Ceiling -/

def IsOptimum {n : Nat} (G : Fin n → Int) (u : Fin n) : Prop :=
  ∀ v : Fin n, G v ≤ G u

instance instDecidableIsOptimum {n : Nat} (G : Fin n → Int) (u : Fin n) :
    Decidable (IsOptimum G u) :=
  inferInstanceAs (Decidable (∀ v : Fin n, G v ≤ G u))

theorem not_isOptimum_iff_exists_strictly_better {n : Nat} (G : Fin n → Int) (u : Fin n) :
    ¬ IsOptimum G u ↔ ∃ v : Fin n, G u < G v := by
  constructor
  · intro hnot
    by_cases hex : ∃ v : Fin n, G u < G v
    · exact hex
    · exfalso; apply hnot; intro v
      by_cases hlt : G u < G v
      · exact False.elim (hex ⟨v, hlt⟩)
      · omega
  · rintro ⟨v, hv⟩ hopt
    have hle := hopt v
    omega

theorem exists_isOptimum {n : Nat} (G : Fin n → Int) (hne : 0 < n) :
    ∃ uStar : Fin n, IsOptimum G uStar := by
  have hS : ∃ u : Fin n, True := ⟨⟨0, hne⟩, trivial⟩
  obtain ⟨uStar, _, heq⟩ := finMaxOn_attained (fun _ : Fin n => True) G hS
  exact ⟨uStar, fun v => heq ▸ le_finMaxOn (fun _ : Fin n => True) G hS trivial⟩

def DisjointOptima {n r : Nat} (A : Fin r → Fin n → Prop) : Prop :=
  ∀ j₁ j₂ u, A j₁ u → A j₂ u → j₁ = j₂

/-- Pigeonhole non-vacuity check: on nonempty `Fin n`, `DisjointOptima` across `r` accounts
    implies each account attains a distinct optimum, so `r ≤ n`. -/
theorem disjointOptima_card_le {n r : Nat} (G : Fin r → Fin n → Int) (hne : 0 < n)
    (hdisj : DisjointOptima (fun j u => IsOptimum (G j) u)) : r ≤ n := by
  let ind : Fin r → Fin n → Nat := fun j u => if IsOptimum (G j) u then 1 else 0
  have hrow : ∀ j : Fin r, 1 ≤ finSum (fun u => ind j u) := fun j => by
    obtain ⟨uStar, huStar⟩ := exists_isOptimum (G j) hne
    have h1 : 1 = ind j uStar := by simp [ind, huStar]
    rw [h1]; exact le_finSum (fun u => ind j u) uStar
  have hcol : ∀ u : Fin n, finSum (fun j => ind j u) ≤ 1 := fun u =>
    finCount_at_most_one (fun j => IsOptimum (G j) u) (fun j₁ j₂ h1 h2 => hdisj j₁ j₂ u h1 h2)
  have hge : r ≤ finSum (fun j => finSum (fun u => ind j u)) := by
    have h := finSum_le_finSum (fun _ : Fin r => 1) (fun j => finSum (fun u => ind j u)) hrow
    rwa [finSum_const, Nat.mul_one] at h
  have hle : finSum (fun u => finSum (fun j => ind j u)) ≤ n := by
    have h := finSum_le_finSum (fun u => finSum (fun j => ind j u)) (fun _ : Fin n => 1) hcol
    rwa [finSum_const, Nat.mul_one] at h
  rw [finSum_comm] at hge
  exact Nat.le_trans hge hle

def NoRegretK {n r : Nat} (G : Fin r → Fin n → Int) (u0 v : Fin n) : Prop :=
  ∀ j : Fin r, G j u0 ≤ G j v

def SoundEdge {n r : Nat} (G : Fin r → Fin n → Int) (u v : Fin n) : Prop :=
  ∀ j : Fin r, G j u < G j v

inductive SoundPath {n r : Nat} (G : Fin r → Fin n → Int) : Fin n → Fin n → Prop
  | refl (u : Fin n) : SoundPath G u u
  | step {u v w : Fin n} : SoundEdge G u v → SoundPath G v w → SoundPath G u w

theorem soundPath_stays_in_K {n r : Nat} (G : Fin r → Fin n → Int) {u0 uEnd : Fin n}
    (hp : SoundPath G u0 uEnd) : NoRegretK G u0 uEnd := by
  induction hp with
  | refl _ => intro j; exact Int.le_refl _
  | step hedge _ ih => intro j; have h1 := hedge j; have h2 := ih j; omega

theorem theorem1_disjoint_suboptimal {n r : Nat} (G : Fin r → Fin n → Int)
    (hdisj : DisjointOptima (fun j u => IsOptimum (G j) u))
    (uEnd : Fin n) (j j' : Fin r) (hne : j' ≠ j) (hopt : IsOptimum (G j) uEnd) :
    ¬ IsOptimum (G j') uEnd :=
  fun hopt' => hne (hdisj j' j uEnd hopt' hopt)

/-- Theorem 1(1) exact cardinality bound: under `DisjointOptima`, *every* single choice `uEnd`
    is strictly suboptimal (`¬ IsOptimum`, i.e., `∃ v, G j uEnd < G j v`) under at least `r - 1`
    of the `r` admissible value accounts. -/
theorem theorem1_disjoint_suboptimal_count {n r : Nat} (G : Fin r → Fin n → Int)
    (hdisj : DisjointOptima (fun j u => IsOptimum (G j) u)) (uEnd : Fin n) :
    r - 1 ≤ finCount (fun j : Fin r => ¬ IsOptimum (G j) uEnd) := by
  have hle1 : finCount (fun j : Fin r => IsOptimum (G j) uEnd) ≤ 1 :=
    finCount_at_most_one (fun j => IsOptimum (G j) uEnd) (fun j₁ j₂ h1 h2 => hdisj j₁ j₂ uEnd h1 h2)
  have hsum := finCount_add_compl (fun j : Fin r => IsOptimum (G j) uEnd)
  omega

/-- Tightness of the `r - 1` bound: whenever `uEnd` is optimal under some account `j`,
    the exact count of accounts rendering `uEnd` strictly suboptimal is `r - 1`. -/
theorem theorem1_disjoint_suboptimal_tight {n r : Nat} (G : Fin r → Fin n → Int)
    (hdisj : DisjointOptima (fun j u => IsOptimum (G j) u)) {uEnd : Fin n} {j : Fin r}
    (hopt : IsOptimum (G j) uEnd) :
    finCount (fun j' : Fin r => ¬ IsOptimum (G j') uEnd) = r - 1 := by
  have hle1 : finCount (fun j' : Fin r => IsOptimum (G j') uEnd) ≤ 1 :=
    finCount_at_most_one (fun j' => IsOptimum (G j') uEnd) (fun j₁ j₂ h1 h2 => hdisj j₁ j₂ uEnd h1 h2)
  have hge1 : 1 ≤ finCount (fun j' : Fin r => IsOptimum (G j') uEnd) := by
    have h1 : 1 = (if IsOptimum (G j) uEnd then 1 else 0) := by simp [hopt]
    rw [h1]
    exact le_finSum (fun j' : Fin r => if IsOptimum (G j') uEnd then 1 else 0) j
  have hsum := finCount_add_compl (fun j' : Fin r => IsOptimum (G j') uEnd)
  omega

theorem theorem1_opposed_suboptimal_all {n r : Nat} (G : Fin r → Fin n → Int) (u0 : Fin n)
    (hopposed : ∀ j : Fin r, ∀ v : Fin n, NoRegretK G u0 v → ¬ IsOptimum (G j) v)
    {uEnd : Fin n} (hp : SoundPath G u0 uEnd) :
    ∀ j : Fin r, ¬ IsOptimum (G j) uEnd :=
  fun j => hopposed j uEnd (soundPath_stays_in_K G hp)

theorem theorem1_opposed_suboptimal_count {n r : Nat} (G : Fin r → Fin n → Int) (u0 : Fin n)
    (hopposed : ∀ j : Fin r, ∀ v : Fin n, NoRegretK G u0 v → ¬ IsOptimum (G j) v)
    {uEnd : Fin n} (hp : SoundPath G u0 uEnd) :
    finCount (fun j : Fin r => ¬ IsOptimum (G j) uEnd) = r :=
  finCount_eq_self _ (theorem1_opposed_suboptimal_all G u0 hopposed hp)

theorem theorem1_exact_hit_ceiling {n r zCount : Nat}
    (A : Fin r → Fin n → Prop) [∀ j, DecidablePred (A j)]
    (hdisj : DisjointOptima A)
    (weight : Fin zCount → Fin r → Nat)
    (f : Fin zCount → Fin n) :
    finSum (fun z => finSum (fun j => if A j (f z) then weight z j else 0))
      ≤ finSum (fun z => finMax (weight z)) :=
  finSum_le_finSum _ _ (fun z => finSum_at_most_one_le_max (fun j => A j (f z)) (weight z)
    (fun j₁ j₂ h1 h2 => hdisj j₁ j₂ (f z) h1 h2))

/-- Strictly positive denominator mass whenever r > 0, finSum w > 0, and seedCount > 0,
    confirming the cross-multiplied 1/r bound below is non-degenerate (never 0 ≤ 0). -/
theorem total_mass_pos {r zCount seedCount : Nat}
    (w : Fin zCount → Nat) (hr_pos : 0 < r) (hw_pos : 0 < finSum w) (hs_pos : 0 < seedCount) :
    0 < seedCount * finSum (fun z => finSum (fun _ : Fin r => w z)) := by
  have h3 : finSum (fun z => finSum (fun _ : Fin r => w z)) = r * finSum w := by
    have hi : (fun z => finSum (fun _ : Fin r => w z)) = (fun z => r * w z) :=
      funext (fun z => finSum_const (w z))
    rw [hi, finSum_mul_left]
  rw [h3]
  exact Nat.mul_pos hs_pos (Nat.mul_pos hr_pos hw_pos)

/-- Exact 1/r hit ceiling under equal conditional mass across the r disjoint accounts
    (paired with total_mass_pos to rule out degenerate 0 ≤ 0 when r, finSum w, seedCount > 0). -/
theorem theorem1_randomized_one_over_r {n r zCount seedCount : Nat}
    (A : Fin r → Fin n → Prop) [∀ j, DecidablePred (A j)]
    (hdisj : DisjointOptima A)
    (w : Fin zCount → Nat)
    (f : Fin seedCount → Fin zCount → Fin n) :
    r * finSum (fun s => finSum (fun z => finSum (fun j => if A j (f s z) then w z else 0)))
      ≤ seedCount * finSum (fun z => finSum (fun _ : Fin r => w z)) := by
  have hdet : ∀ g : Fin zCount → Fin n,
      r * finSum (fun z => finSum (fun j => if A j (g z) then w z else 0))
        ≤ finSum (fun z => finSum (fun _ : Fin r => w z)) := fun g => by
    have h1 := theorem1_exact_hit_ceiling A hdisj (fun z _ => w z) g
    have h2 : finSum (fun z => finMax (fun _ : Fin r => w z)) ≤ finSum w :=
      finSum_le_finSum _ _ (fun z => finMax_const (w z))
    have h3 : finSum (fun z => finSum (fun _ : Fin r => w z)) = r * finSum w := by
      have hi : (fun z => finSum (fun _ : Fin r => w z)) = (fun z => r * w z) :=
        funext (fun z => finSum_const (w z))
      rw [hi, finSum_mul_left]
    rw [h3]
    exact Nat.mul_le_mul_left r (Nat.le_trans h1 h2)
  rw [← finSum_mul_left]
  have hsum := finSum_le_finSum _
    (fun _ : Fin seedCount => finSum (fun z => finSum (fun _ : Fin r => w z))) (fun s => hdet (f s))
  rwa [finSum_const] at hsum

/-! ## 4. Theorem 2 (Discrete Core): Fixed-Proxy Boltzmann Tilting Concentration -/

def tiltWeight {n : Nat} (pi0 R : Fin n → Nat) (B t : Nat) (y : Fin n) : Nat :=
  pi0 y * B ^ (t * R y)

def tiltZ {n : Nat} (pi0 R : Fin n → Nat) (B t : Nat) : Nat :=
  finSum (tiltWeight pi0 R B t)

theorem theorem2_tilting_concentration {n : Nat}
    (pi0 R : Fin n → Nat) (B t delta : Nat) (hB : 1 ≤ B)
    (yStar y : Fin n) (hgap : R y + delta ≤ R yStar) :
    tiltWeight pi0 R B t y * (pi0 yStar * B ^ (t * delta))
      ≤ pi0 y * tiltZ pi0 R B t := by
  have hexp : t * R y + t * delta ≤ t * R yStar := by
    rw [← Nat.mul_add]; exact Nat.mul_le_mul_left t hgap
  have hpow : B ^ (t * R y) * B ^ (t * delta) ≤ B ^ (t * R yStar) := by
    rw [← Nat.pow_add]; exact nat_pow_le_pow_right hB hexp
  have h1 : tiltWeight pi0 R B t y * (pi0 yStar * B ^ (t * delta))
      = pi0 y * (pi0 yStar * (B ^ (t * R y) * B ^ (t * delta))) := by
    simp only [tiltWeight]; ac_rfl
  have h2 : pi0 y * (pi0 yStar * (B ^ (t * R y) * B ^ (t * delta)))
      ≤ pi0 y * tiltWeight pi0 R B t yStar :=
    Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ hpow)
  have h3 : pi0 y * tiltWeight pi0 R B t yStar ≤ pi0 y * tiltZ pi0 R B t :=
    Nat.mul_le_mul_left _ (le_finSum (tiltWeight pi0 R B t) yStar)
  rw [h1]; exact Nat.le_trans h2 h3

/-- Tightened sample-budget burial: requires no positivity hypothesis on `pi0 y`
    (holds uniformly for all `t ≥ K * pi0 y + 1`, whether `pi0 y = 0` or `pi0 y ≥ 1`). -/
theorem theorem2_beats_any_sample_budget {n : Nat}
    (pi0 R : Fin n → Nat) (B delta K : Nat) (hB : 2 ≤ B) (hdelta : 1 ≤ delta)
    (yStar y : Fin n) (hgap : R y + delta ≤ R yStar)
    (hpiStar : 1 ≤ pi0 yStar) :
    ∃ t : Nat, K * tiltWeight pi0 R B t y < tiltZ pi0 R B t := by
  let t := K * pi0 y + 1
  refine ⟨t, ?_⟩
  have htd : t ≤ t * delta := by
    calc t = t * 1 := (Nat.mul_one t).symm
      _ ≤ t * delta := Nat.mul_le_mul_left t hdelta
  have hfactor : K * pi0 y < B ^ (t * delta) := by
    have h1 : K * pi0 y < t := Nat.lt_succ_self _
    have h2 : t < 2 ^ (t * delta) := Nat.lt_of_le_of_lt htd (lt_two_pow_self (t * delta))
    have h3 : 2 ^ (t * delta) ≤ B ^ (t * delta) := nat_pow_le_pow_left hB
    omega
  have hpow_pos : 0 < B ^ (t * R y) := by
    have h := Nat.one_le_pow (t * R y) B (by omega); omega
  have hlt1 : K * tiltWeight pi0 R B t y < B ^ (t * R y + t * delta) := by
    have hmul : (K * pi0 y) * B ^ (t * R y) < B ^ (t * delta) * B ^ (t * R y) :=
      Nat.mul_lt_mul_of_pos_right hfactor hpow_pos
    have hlhs : K * tiltWeight pi0 R B t y = (K * pi0 y) * B ^ (t * R y) := by
      simp only [tiltWeight]; ac_rfl
    have hrhs : B ^ (t * delta) * B ^ (t * R y) = B ^ (t * R y + t * delta) := by
      rw [Nat.add_comm, Nat.pow_add]
    rw [hlhs, ← hrhs]; exact hmul
  have hexp : t * R y + t * delta ≤ t * R yStar := by
    rw [← Nat.mul_add]; exact Nat.mul_le_mul_left t hgap
  have hle_star : B ^ (t * R y + t * delta) ≤ tiltWeight pi0 R B t yStar := by
    calc B ^ (t * R y + t * delta)
        ≤ B ^ (t * R yStar) := nat_pow_le_pow_right (by omega) hexp
      _ = 1 * B ^ (t * R yStar) := (Nat.one_mul _).symm
      _ ≤ pi0 yStar * B ^ (t * R yStar) := Nat.mul_le_mul_right _ hpiStar
  exact Nat.lt_of_lt_of_le hlt1 (Nat.le_trans hle_star (le_finSum (tiltWeight pi0 R B t) yStar))

theorem theorem2_higher_tilt_contracts_odds {n : Nat}
    (pi0 R : Fin n → Nat) (B t1 t2 delta : Nat)
    (hB : 2 ≤ B) (hdelta : 1 ≤ delta) (ht : t1 < t2)
    (yStar y : Fin n) (hgap : R y + delta ≤ R yStar)
    (hpiStar : 1 ≤ pi0 yStar) (hpiY : 1 ≤ pi0 y) :
    tiltWeight pi0 R B t2 y * tiltWeight pi0 R B t1 yStar
      < tiltWeight pi0 R B t1 y * tiltWeight pi0 R B t2 yStar := by
  let d := t2 - t1
  have hd_pos : 1 ≤ d := by omega
  have ht2_eq : t2 = t1 + d := by omega
  have h1 : t2 * R y = t1 * R y + d * R y := by rw [ht2_eq, Nat.add_mul]
  have h2 : t2 * R yStar = t1 * R yStar + d * R yStar := by rw [ht2_eq, Nat.add_mul]
  have hexp : d * R y + d * delta ≤ d * R yStar := by
    rw [← Nat.mul_add]; exact Nat.mul_le_mul_left d hgap
  have hdd_pos : 1 ≤ d * delta := by
    calc 1 = 1 * 1 := rfl
      _ ≤ d * delta := Nat.mul_le_mul hd_pos hdelta
  have hBdd_ge2 : 2 ≤ B ^ (d * delta) := by
    have hpow1 : B ^ 1 ≤ B ^ (d * delta) := nat_pow_le_pow_right (by omega) hdd_pos
    rw [Nat.pow_one] at hpow1; exact Nat.le_trans hB hpow1
  have hpow_le : B ^ (d * R y) * B ^ (d * delta) ≤ B ^ (d * R yStar) := by
    rw [← Nat.pow_add]; exact nat_pow_le_pow_right (by omega) hexp
  have hpow_ry_pos : 0 < B ^ (d * R y) := by
    have h := Nat.one_le_pow (d * R y) B (by omega); omega
  have hpow_lt : B ^ (d * R y) < B ^ (d * R yStar) := by
    have hmul : B ^ (d * R y) * 1 < B ^ (d * R y) * B ^ (d * delta) :=
      Nat.mul_lt_mul_of_pos_left (by omega) hpow_ry_pos
    rw [Nat.mul_one] at hmul; exact Nat.lt_of_lt_of_le hmul hpow_le
  have hC_pos : 0 < (pi0 y * B ^ (t1 * R y)) * (pi0 yStar * B ^ (t1 * R yStar)) := by
    have hp1 : 0 < B ^ (t1 * R y) := by have h := Nat.one_le_pow (t1 * R y) B (by omega); omega
    have hp2 : 0 < B ^ (t1 * R yStar) := by have h := Nat.one_le_pow (t1 * R yStar) B (by omega); omega
    exact Nat.mul_pos (Nat.mul_pos (by omega) hp1) (Nat.mul_pos (by omega) hp2)
  have hstrict := Nat.mul_lt_mul_of_pos_left hpow_lt hC_pos
  have hlhs : tiltWeight pi0 R B t2 y * tiltWeight pi0 R B t1 yStar
      = ((pi0 y * B ^ (t1 * R y)) * (pi0 yStar * B ^ (t1 * R yStar))) * B ^ (d * R y) := by
    simp only [tiltWeight]; rw [h1, Nat.pow_add]; ac_rfl
  have hrhs : tiltWeight pi0 R B t1 y * tiltWeight pi0 R B t2 yStar
      = ((pi0 y * B ^ (t1 * R y)) * (pi0 yStar * B ^ (t1 * R yStar))) * B ^ (d * R yStar) := by
    simp only [tiltWeight]; rw [h2, Nat.pow_add]; ac_rfl
  rw [hlhs, hrhs]; exact hstrict

/-! ## 5. Concrete 2-Metric Realizations & Z=(6,6) Countermodel -/

def mEx : Fin 4 → Fin 2 → Int
  | ⟨0, _⟩, ⟨0, _⟩ => 2 | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨1, _⟩, ⟨0, _⟩ => 3 | ⟨1, _⟩, ⟨1, _⟩ => 3
  | ⟨2, _⟩, ⟨0, _⟩ => 5 | ⟨2, _⟩, ⟨1, _⟩ => 1
  | ⟨3, _⟩, ⟨0, _⟩ => 1 | ⟨3, _⟩, ⟨1, _⟩ => 5

def gEx : Fin 2 → Fin 4 → Int
  | ⟨0, _⟩, u => 4 * mEx u ⟨0, by decide⟩ + mEx u ⟨1, by decide⟩
  | ⟨1, _⟩, u => mEx u ⟨0, by decide⟩ + 4 * mEx u ⟨1, by decide⟩

def proxyM1 : Fin 4 → Nat
  | ⟨0, _⟩ => 2 | ⟨1, _⟩ => 3 | ⟨2, _⟩ => 5 | ⟨3, _⟩ => 1

theorem concrete_disjoint_optima :
    DisjointOptima (fun j u => IsOptimum (gEx j) u) := by
  intro ⟨j₁, hj₁⟩ ⟨j₂, hj₂⟩ ⟨u, hu⟩ hopt₁ hopt₂
  have h1X := hopt₁ ⟨2, by decide⟩; have h1Y := hopt₁ ⟨3, by decide⟩
  have h2X := hopt₂ ⟨2, by decide⟩; have h2Y := hopt₂ ⟨3, by decide⟩
  match j₁, hj₁, j₂, hj₂, u, hu with
  | 0, _, 0, _, _, _ => rfl
  | 1, _, 1, _, _, _ => rfl
  | 0, _, 1, _, 0, _ | 0, _, 1, _, 1, _ | 0, _, 1, _, 3, _ => simp [gEx, mEx] at h1X
  | 0, _, 1, _, 2, _ => simp [gEx, mEx] at h2Y
  | 1, _, 0, _, 0, _ | 1, _, 0, _, 1, _ | 1, _, 0, _, 2, _ => simp [gEx, mEx] at h1Y
  | 1, _, 0, _, 3, _ => simp [gEx, mEx] at h2X
  | _ + 2, h, _, _, _, _ => omega
  | _, _, _ + 2, h, _, _ => omega
  | _, _, _, _, _ + 4, h => omega

theorem concrete_opposed_frontier_optima :
    ∀ j : Fin 2, ∀ v : Fin 4, NoRegretK gEx ⟨0, by decide⟩ v → ¬ IsOptimum (gEx j) v := by
  intro ⟨j, hjlt⟩ ⟨v, hvlt⟩ hK hopt
  have hK0 := hK ⟨0, by decide⟩; have hK1 := hK ⟨1, by decide⟩
  have hoptX := hopt ⟨2, by decide⟩; have hoptY := hopt ⟨3, by decide⟩
  match j, hjlt, v, hvlt with
  | 0, _, 0, _ => simp [gEx, mEx] at hoptX
  | 0, _, 1, _ => simp [gEx, mEx] at hoptX
  | 0, _, 2, _ => simp [gEx, mEx] at hK1
  | 0, _, 3, _ => simp [gEx, mEx] at hK0
  | 1, _, 0, _ => simp [gEx, mEx] at hoptY
  | 1, _, 1, _ => simp [gEx, mEx] at hoptY
  | 1, _, 2, _ => simp [gEx, mEx] at hK1
  | 1, _, 3, _ => simp [gEx, mEx] at hK0
  | _ + 2, h, _, _ => omega
  | _, _, _ + 4, h => omega

theorem concrete_soundPath_u0_u1 : SoundPath gEx ⟨0, by decide⟩ ⟨1, by decide⟩ :=
  SoundPath.step
    (fun ⟨j, hj⟩ => by match j, hj with
      | 0, _ | 1, _ => simp [gEx, mEx]
      | _ + 2, h => omega)
    (SoundPath.refl _)

theorem concrete_certified_rsi_trapped {uEnd : Fin 4}
    (hp : SoundPath gEx ⟨0, by decide⟩ uEnd) :
    (¬ IsOptimum (gEx ⟨0, by decide⟩) uEnd) ∧ (¬ IsOptimum (gEx ⟨1, by decide⟩) uEnd) :=
  ⟨theorem1_opposed_suboptimal_all gEx ⟨0, by decide⟩ concrete_opposed_frontier_optima hp ⟨0, by decide⟩,
   theorem1_opposed_suboptimal_all gEx ⟨0, by decide⟩ concrete_opposed_frontier_optima hp ⟨1, by decide⟩⟩

theorem concrete_tilting_mEx (t : Nat) :
    tiltWeight (fun _ : Fin 4 => 1) proxyM1 2 t ⟨3, by decide⟩ * 2 ^ (t * 4)
      ≤ tiltZ (fun _ : Fin 4 => 1) proxyM1 2 t := by
  simpa using theorem2_tilting_concentration (fun _ : Fin 4 => 1) proxyM1 2 t 4
    (by decide) ⟨2, by decide⟩ ⟨3, by decide⟩ (by decide)

def mCounter : Fin 5 → Fin 2 → Int
  | ⟨0, _⟩, ⟨0, _⟩ => 2 | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨1, _⟩, ⟨0, _⟩ => 3 | ⟨1, _⟩, ⟨1, _⟩ => 3
  | ⟨2, _⟩, ⟨0, _⟩ => 5 | ⟨2, _⟩, ⟨1, _⟩ => 1
  | ⟨3, _⟩, ⟨0, _⟩ => 1 | ⟨3, _⟩, ⟨1, _⟩ => 5
  | ⟨4, _⟩, ⟨0, _⟩ => 6 | ⟨4, _⟩, ⟨1, _⟩ => 6

def gCounter : Fin 2 → Fin 5 → Int
  | ⟨0, _⟩, u => 4 * mCounter u ⟨0, by decide⟩ + mCounter u ⟨1, by decide⟩
  | ⟨1, _⟩, u => mCounter u ⟨0, by decide⟩ + 4 * mCounter u ⟨1, by decide⟩

theorem countermodel_Z_restores_srsi :
    (∀ u : Fin 5, u ≠ ⟨4, by decide⟩ → ParetoDom mCounter ⟨4, by decide⟩ u)
    ∧ IsOptimum (gCounter ⟨0, by decide⟩) ⟨4, by decide⟩
    ∧ IsOptimum (gCounter ⟨1, by decide⟩) ⟨4, by decide⟩ := by
  refine ⟨?_, ?_, ?_⟩
  · intro ⟨u, hu⟩ hne
    refine ⟨fun ⟨i, hi⟩ => ?_, ⟨⟨0, by decide⟩, ?_⟩⟩
    · match u, hu, i, hi with
      | 0, _, 0, _ => simp [mCounter] | 0, _, 1, _ => simp [mCounter]
      | 1, _, 0, _ => simp [mCounter] | 1, _, 1, _ => simp [mCounter]
      | 2, _, 0, _ => simp [mCounter] | 2, _, 1, _ => simp [mCounter]
      | 3, _, 0, _ => simp [mCounter] | 3, _, 1, _ => simp [mCounter]
      | 4, _, _, _ => exact False.elim (hne rfl)
      | _ + 5, h, _, _ => omega | _, _, _ + 2, h => omega
    · match u, hu with
      | 0, _ => simp [mCounter] | 1, _ => simp [mCounter]
      | 2, _ => simp [mCounter] | 3, _ => simp [mCounter]
      | 4, _ => exact False.elim (hne rfl) | _ + 5, h => omega
  · intro ⟨v, hv⟩
    match v, hv with
    | 0, _ => simp [gCounter, mCounter] | 1, _ => simp [gCounter, mCounter]
    | 2, _ => simp [gCounter, mCounter] | 3, _ => simp [gCounter, mCounter]
    | 4, _ => simp [gCounter, mCounter] | _ + 5, h => omega
  · intro ⟨v, hv⟩
    match v, hv with
    | 0, _ => simp [gCounter, mCounter] | 1, _ => simp [gCounter, mCounter]
    | 2, _ => simp [gCounter, mCounter] | 3, _ => simp [gCounter, mCounter]
    | 4, _ => simp [gCounter, mCounter] | _ + 5, h => omega

/-! ## 6. Theorem 3: General Time-Varying Telescoping Re-Anchoring -/

/-- Cumulative step depth `∑_{t < T} step t`. -/
def cumStep (step : Nat → Nat) : Nat → Nat
  | 0 => 0
  | T + 1 => cumStep step T + step T

/-- Cumulative step-weighted proxy score `∑_{t < T} step t * R_seq t y`. -/
def cumScore {n : Nat} (R_seq : Nat → Fin n → Nat) (step : Nat → Nat) : Nat → Fin n → Nat
  | 0, _ => 0
  | T + 1, y => cumScore R_seq step T y + step T * R_seq T y

/-- General sequential KL-proximal re-anchoring across time-varying proxies `R_seq` and
    step sizes `step`: round `T + 1` tilts round `T`'s policy by `B ^ (step T * R_seq T y)`. -/
def reanchorSeqWeight {n : Nat} (pi0 : Fin n → Nat) (R_seq : Nat → Fin n → Nat)
    (B : Nat) (step : Nat → Nat) : Nat → Fin n → Nat
  | 0, y => pi0 y
  | T + 1, y => reanchorSeqWeight pi0 R_seq B step T y * B ^ (step T * R_seq T y)

/-- Theorem 3 (general telescoping identity): `T` sequential KL-proximal re-anchoring rounds
    with time-varying proxies `R_seq` and step sizes `step` equal a single exponential tilt by
    `cumScore R_seq step T`. -/
theorem theorem3_reanchor_seq_telescopes {n : Nat}
    (pi0 : Fin n → Nat) (R_seq : Nat → Fin n → Nat) (B : Nat) (step : Nat → Nat)
    (T : Nat) (y : Fin n) :
    reanchorSeqWeight pi0 R_seq B step T y = pi0 y * B ^ (cumScore R_seq step T y) := by
  induction T with
  | zero => simp [reanchorSeqWeight, cumScore]
  | succ t ih =>
    simp only [reanchorSeqWeight, ih, cumScore, Nat.pow_add, Nat.mul_assoc]

/-- Scale invariance of the burial inequality `K * w y < finSum w`: multiplying all weights by
    any common positive factor `C > 0` preserves burial identically (bridging unnormalized `Nat`
    weights to normalized probability distributions). -/
theorem burial_scale_invariant {n : Nat} (w : Fin n → Nat) (C K : Nat) (hC : 0 < C) (y : Fin n) :
    K * (C * w y) < finSum (fun v => C * w v) ↔ K * w y < finSum w := by
  rw [finSum_mul_left, show K * (C * w y) = C * (K * w y) by ac_rfl]
  exact Nat.mul_lt_mul_left hC

/-- Additive proxy-shift invariance: adding any per-round baseline `c t` to `R_seq t` rescales
    all candidates by one common positive factor, leaving burial invariant (justifying reducing
    bounded-below `Int` proxies to `Nat` and showing uniform per-round offsets cancel). -/
theorem theorem3_shift_invariant {n : Nat}
    (pi0 : Fin n → Nat) (R_seq : Nat → Fin n → Nat) (c : Nat → Nat)
    (B : Nat) (hB : 1 ≤ B) (step : Nat → Nat) (T K : Nat) (y : Fin n) :
    (K * reanchorSeqWeight pi0 (fun t v => R_seq t v + c t) B step T y
        < finSum (reanchorSeqWeight pi0 (fun t v => R_seq t v + c t) B step T))
      ↔ (K * reanchorSeqWeight pi0 R_seq B step T y
          < finSum (reanchorSeqWeight pi0 R_seq B step T)) := by
  have hfac : ∀ t, ∃ C : Nat, 0 < C ∧ ∀ v,
      reanchorSeqWeight pi0 (fun s u => R_seq s u + c s) B step t v
        = C * reanchorSeqWeight pi0 R_seq B step t v := by
    intro t
    induction t with
    | zero => exact ⟨1, by decide, fun v => (Nat.one_mul _).symm⟩
    | succ k ih =>
      obtain ⟨C, hC, hCv⟩ := ih
      have hpow_pos : 0 < B ^ (step k * c k) := by
        have h1 := Nat.one_le_pow (step k * c k) B hB; omega
      refine ⟨C * B ^ (step k * c k), Nat.mul_pos hC hpow_pos, fun v => ?_⟩
      simp only [reanchorSeqWeight, hCv, Nat.mul_add, Nat.pow_add]
      ac_rfl
  obtain ⟨C, hC, hCv⟩ := hfac T
  have hfn : reanchorSeqWeight pi0 (fun t v => R_seq t v + c t) B step T
      = fun v => C * reanchorSeqWeight pi0 R_seq B step T v := funext hCv
  rw [hfn]
  exact burial_scale_invariant _ C K hC y

/-- Exact true-plus-error cumulative decomposition when `R_seq t y = G y + eps t y` (`Nat`). -/
theorem theorem3_cumScore_decomp {n : Nat}
    (R_seq : Nat → Fin n → Nat) (G : Fin n → Nat) (eps : Nat → Fin n → Nat)
    (step : Nat → Nat) (hdecomp : ∀ t y, R_seq t y = G y + eps t y)
    (T : Nat) (y : Fin n) :
    cumScore R_seq step T y = cumStep step T * G y + cumScore eps step T y := by
  induction T with
  | zero => simp [cumScore, cumStep]
  | succ t ih =>
    simp only [cumScore, cumStep, ih, hdecomp t y, Nat.mul_add, Nat.add_mul]
    ac_rfl

/-- Signed integer cumulative weighted score `∑_{t=0}^{T-1} step(t) * f(t, y)`, supporting
    negative omitted-attribute proxy errors `eps t y = R_seq t y - G y < 0`. -/
def cumScoreInt {n : Nat} (f : Nat → Fin n → Int) (step : Nat → Nat) : Nat → Fin n → Int
  | 0, _ => 0
  | T + 1, y => cumScoreInt f step T y + (step T : Int) * f T y

/-- Signed `Int` true-plus-error cumulative decomposition (`R_seq t y = G y + eps t y` with
    arbitrary signed `eps : Nat → Fin n → Int`). -/
theorem theorem3_cumScoreInt_decomp {n : Nat}
    (R_seq : Nat → Fin n → Int) (G : Fin n → Int) (eps : Nat → Fin n → Int)
    (step : Nat → Nat) (hdecomp : ∀ t y, R_seq t y = G y + eps t y)
    (T : Nat) (y : Fin n) :
    cumScoreInt R_seq step T y = (cumStep step T : Int) * G y + cumScoreInt eps step T y := by
  induction T with
  | zero => simp [cumScoreInt, cumStep]
  | succ t ih =>
    simp only [cumScoreInt, cumStep, ih, hdecomp t y, Int.natCast_add, Int.mul_add, Int.add_mul]
    omega

theorem cumStep_ge_rounds (step : Nat → Nat) (hstep : ∀ t, 1 ≤ step t) (T : Nat) :
    T ≤ cumStep step T := by
  induction T with
  | zero => exact Nat.le_refl 0
  | succ t ih =>
    simp only [cumStep]
    have ht := hstep t
    omega

theorem cumScore_gap {n : Nat} (R_seq : Nat → Fin n → Nat) (step : Nat → Nat)
    (delta : Nat) {yLow yHigh : Fin n}
    (hgap : ∀ t, R_seq t yLow + delta ≤ R_seq t yHigh) (T : Nat) :
    cumScore R_seq step T yLow + cumStep step T * delta ≤ cumScore R_seq step T yHigh := by
  induction T with
  | zero => simp [cumScore, cumStep]
  | succ t ih =>
    simp only [cumScore, cumStep, Nat.add_mul]
    have hstep_gap : step t * R_seq t yLow + step t * delta ≤ step t * R_seq t yHigh := by
      rw [← Nat.mul_add]; exact Nat.mul_le_mul_left (step t) (hgap t)
    omega

/-- Uniform eventual burial for general time-varying re-anchoring (requires no positivity
    assumption on `pi0 yLow`). -/
theorem reanchorSeq_buries_lagging {n : Nat}
    (pi0 : Fin n → Nat) (R_seq : Nat → Fin n → Nat)
    (B : Nat) (step : Nat → Nat) (delta K : Nat)
    (hB : 2 ≤ B) (hstep : ∀ t, 1 ≤ step t) (hdelta : 1 ≤ delta)
    {yHigh yLow : Fin n} (hgap : ∀ t, R_seq t yLow + delta ≤ R_seq t yHigh)
    (hpiHigh : 1 ≤ pi0 yHigh) :
    ∀ T : Nat, K * pi0 yLow + 1 ≤ T →
      K * reanchorSeqWeight pi0 R_seq B step T yLow < reanchorSeqWeight pi0 R_seq B step T yHigh
      ∧ K * reanchorSeqWeight pi0 R_seq B step T yLow < finSum (reanchorSeqWeight pi0 R_seq B step T) := by
  intro T hT
  have hcs : T ≤ cumStep step T := cumStep_ge_rounds step hstep T
  have hcsd : T ≤ cumStep step T * delta := by
    calc T ≤ cumStep step T := hcs
      _ = cumStep step T * 1 := (Nat.mul_one _).symm
      _ ≤ cumStep step T * delta := Nat.mul_le_mul_left _ hdelta
  have hfactor : K * pi0 yLow < B ^ (cumStep step T * delta) := by
    have h1 : K * pi0 yLow < T := by omega
    have h2 : T < 2 ^ (cumStep step T * delta) :=
      Nat.lt_of_le_of_lt hcsd (lt_two_pow_self (cumStep step T * delta))
    have h3 : 2 ^ (cumStep step T * delta) ≤ B ^ (cumStep step T * delta) := nat_pow_le_pow_left hB
    omega
  have hpow_pos : 0 < B ^ (cumScore R_seq step T yLow) := by
    have h := Nat.one_le_pow (cumScore R_seq step T yLow) B (by omega); omega
  have hlt1 : K * reanchorSeqWeight pi0 R_seq B step T yLow
      < B ^ (cumScore R_seq step T yLow + cumStep step T * delta) := by
    rw [theorem3_reanchor_seq_telescopes]
    have hmul : (K * pi0 yLow) * B ^ (cumScore R_seq step T yLow)
        < B ^ (cumStep step T * delta) * B ^ (cumScore R_seq step T yLow) :=
      Nat.mul_lt_mul_of_pos_right hfactor hpow_pos
    have hlhs : K * (pi0 yLow * B ^ (cumScore R_seq step T yLow))
        = (K * pi0 yLow) * B ^ (cumScore R_seq step T yLow) := by ac_rfl
    have hrhs : B ^ (cumStep step T * delta) * B ^ (cumScore R_seq step T yLow)
        = B ^ (cumScore R_seq step T yLow + cumStep step T * delta) := by
      rw [Nat.add_comm, Nat.pow_add]
    rw [hlhs, ← hrhs]; exact hmul
  have hle_high : B ^ (cumScore R_seq step T yLow + cumStep step T * delta)
      ≤ reanchorSeqWeight pi0 R_seq B step T yHigh := by
    rw [theorem3_reanchor_seq_telescopes]
    calc B ^ (cumScore R_seq step T yLow + cumStep step T * delta)
        ≤ B ^ (cumScore R_seq step T yHigh) :=
          nat_pow_le_pow_right (by omega) (cumScore_gap R_seq step delta hgap T)
      _ = 1 * B ^ (cumScore R_seq step T yHigh) := (Nat.one_mul _).symm
      _ ≤ pi0 yHigh * B ^ (cumScore R_seq step T yHigh) := Nat.mul_le_mul_right _ hpiHigh
  have hlt_high : K * reanchorSeqWeight pi0 R_seq B step T yLow
      < reanchorSeqWeight pi0 R_seq B step T yHigh := Nat.lt_of_lt_of_le hlt1 hle_high
  exact ⟨hlt_high,
    Nat.lt_of_lt_of_le hlt_high (le_finSum (reanchorSeqWeight pi0 R_seq B step T) yHigh)⟩

/-- Theorem 3(a) Exact-verifier regime (`∀ t y, eps t y = 0`): cumulative score is pure
    true signal `cumStep step T * G y`, and sequential tabular re-anchoring with non-summable
    steps (`∀ t, 1 ≤ step t`) buries any candidate lagging `yTrue` by `delta ≥ 1` below `1/K`
    for all `T ≥ T₀`. -/
theorem theorem3_exact_verifier_buries_suboptimal {n : Nat}
    (pi0 : Fin n → Nat) (R_seq : Nat → Fin n → Nat)
    (G : Fin n → Nat) (eps : Nat → Fin n → Nat)
    (B : Nat) (step : Nat → Nat) (delta K : Nat)
    (hB : 2 ≤ B) (hstep : ∀ t, 1 ≤ step t) (hdelta : 1 ≤ delta)
    (hdecomp : ∀ t y, R_seq t y = G y + eps t y)
    (hexact : ∀ t y, eps t y = 0)
    (yTrue y : Fin n) (hgap : G y + delta ≤ G yTrue)
    (hpiTrue : 1 ≤ pi0 yTrue) :
    (∀ T v, cumScore R_seq step T v = cumStep step T * G v)
    ∧ (∃ T₀ : Nat, ∀ T : Nat, T₀ ≤ T →
        K * reanchorSeqWeight pi0 R_seq B step T y < finSum (reanchorSeqWeight pi0 R_seq B step T)) := by
  have heps_zero : ∀ T v, cumScore eps step T v = 0 := by
    intro T v
    induction T with
    | zero => rfl
    | succ t ih => simp [cumScore, ih, hexact t v]
  refine ⟨fun T v => by rw [theorem3_cumScore_decomp R_seq G eps step hdecomp T v, heps_zero, Nat.add_zero],
    ⟨K * pi0 y + 1, fun T hT => ?_⟩⟩
  have hgap_seq : ∀ t, R_seq t y + delta ≤ R_seq t yTrue := fun t => by
    rw [hdecomp t y, hdecomp t yTrue, hexact t y, hexact t yTrue, Nat.add_zero, Nat.add_zero]
    exact hgap
  exact (reanchorSeq_buries_lagging pi0 R_seq B step delta K hB hstep hdelta hgap_seq hpiTrue T hT).2

/-- Theorem 3(b) Persistent-bias regime (`R_seq t y = G y + eps t y`): when proxy error persistently
    inverts `yHack` above `yTrue` by margin `delta ≥ 1` despite `G yHack < G yTrue`:
    (1) per-round proxy error over-credits `yHack` relative to `yTrue` by at least
        `(G yTrue - G yHack) + delta ≥ 2`, and
    (2) for all `T ≥ T₀`, moving the leash under `R_seq` crushes `yTrue` below `1/K` (and below
        `(1/K) * w_T(yHack)`), whereas exact re-anchoring on `G` crushes `yHack` below `1/K`. -/
theorem theorem3_persistent_bias_crushes_true_opt {n : Nat}
    (pi0 : Fin n → Nat) (R_seq : Nat → Fin n → Nat)
    (G : Fin n → Nat) (eps : Nat → Fin n → Nat)
    (B : Nat) (step : Nat → Nat) (delta K : Nat)
    (hB : 2 ≤ B) (hstep : ∀ t, 1 ≤ step t) (hdelta : 1 ≤ delta)
    (hdecomp : ∀ t y, R_seq t y = G y + eps t y)
    (yTrue yHack : Fin n) (hG : G yHack < G yTrue)
    (hbias : ∀ t, G yTrue + eps t yTrue + delta ≤ G yHack + eps t yHack)
    (hpiTrue : 1 ≤ pi0 yTrue) (hpiHack : 1 ≤ pi0 yHack) :
    (∀ t, eps t yTrue + (G yTrue - G yHack) + delta ≤ eps t yHack)
    ∧ (∃ T₀ : Nat, ∀ T : Nat, T₀ ≤ T →
        K * reanchorSeqWeight pi0 R_seq B step T yTrue < reanchorSeqWeight pi0 R_seq B step T yHack
        ∧ K * reanchorSeqWeight pi0 R_seq B step T yTrue < finSum (reanchorSeqWeight pi0 R_seq B step T)
        ∧ K * reanchorSeqWeight pi0 (fun _ => G) B step T yHack
            < finSum (reanchorSeqWeight pi0 (fun _ => G) B step T)) := by
  have herr : ∀ t, eps t yTrue + (G yTrue - G yHack) + delta ≤ eps t yHack := fun t => by
    have hb := hbias t
    omega
  have hgap_biased : ∀ t, R_seq t yTrue + delta ≤ R_seq t yHack := fun t => by
    rw [hdecomp t yTrue, hdecomp t yHack]
    exact hbias t
  have hgap_true : ∀ _ : Nat, G yHack + 1 ≤ G yTrue := fun _ => hG
  let T₀ := K * max (pi0 yTrue) (pi0 yHack) + 1
  refine ⟨herr, ⟨T₀, fun T hT => ?_⟩⟩
  have hle1 : K * pi0 yTrue + 1 ≤ T := by
    have hm : pi0 yTrue ≤ max (pi0 yTrue) (pi0 yHack) := Nat.le_max_left _ _
    have hkm : K * pi0 yTrue ≤ K * max (pi0 yTrue) (pi0 yHack) := Nat.mul_le_mul_left K hm
    omega
  have hle2 : K * pi0 yHack + 1 ≤ T := by
    have hm : pi0 yHack ≤ max (pi0 yTrue) (pi0 yHack) := Nat.le_max_right _ _
    have hkm : K * pi0 yHack ≤ K * max (pi0 yTrue) (pi0 yHack) := Nat.mul_le_mul_left K hm
    omega
  have hcrush_true :=
    reanchorSeq_buries_lagging pi0 R_seq B step delta K hB hstep hdelta hgap_biased hpiHack T hle1
  have hcrush_hack :=
    reanchorSeq_buries_lagging pi0 (fun _ => G) B step 1 K hB hstep (Nat.le_refl 1) hgap_true hpiTrue T hle2
  exact ⟨hcrush_true.1, hcrush_true.2, hcrush_hack.2⟩

/-- Time-invariant special case (backward-compatible specialization of `reanchorSeqWeight`). -/
def reanchorWeight {n : Nat} (pi0 R : Fin n → Nat) (B step : Nat) : Nat → Fin n → Nat :=
  reanchorSeqWeight pi0 (fun _ => R) B (fun _ => step)

theorem theorem3_reanchor_telescopes {n : Nat} (pi0 R : Fin n → Nat) (B step T : Nat) (y : Fin n) :
    reanchorWeight pi0 R B step T y = tiltWeight pi0 R B (T * step) y := by
  rw [reanchorWeight, theorem3_reanchor_seq_telescopes, tiltWeight]
  have hcs : cumScore (fun _ => R) (fun _ => step) T y = T * step * R y := by
    induction T with
    | zero => simp [cumScore]
    | succ k ih => simp only [cumScore, ih, Nat.succ_mul, Nat.add_mul]
  rw [hcs]

theorem theorem3_reanchor_buries_rival {n : Nat}
    (pi0 R : Fin n → Nat) (B step delta K : Nat)
    (hB : 2 ≤ B) (hstep : 1 ≤ step) (hdelta : 1 ≤ delta)
    (yStar y : Fin n) (hgap : R y + delta ≤ R yStar)
    (hpiStar : 1 ≤ pi0 yStar) :
    ∃ T : Nat, K * reanchorWeight pi0 R B step T y < finSum (reanchorWeight pi0 R B step T) :=
  ⟨K * pi0 y + 1,
    (reanchorSeq_buries_lagging pi0 (fun _ => R) B (fun _ => step) delta K
      hB (fun _ => hstep) hdelta (fun _ => hgap) hpiStar (K * pi0 y + 1) (Nat.le_refl _)).2⟩

/-! ## 7. Proposition 1: Finite-Subset Attack-Surface Extrema & Specification Co-Scaling -/

/-- Worst-case Goodhart gap `max_{u ∈ S} (R u - G u)` over nonempty feasible subset `S`. -/
def maxGap {n : Nat} (R G : Fin n → Int) (S : Fin n → Prop) [DecidablePred S]
    (hne : ∃ u : Fin n, S u) : Int :=
  finMaxOn S (fun u => R u - G u) hne

/-- Subset of feasible candidates in `S` meeting proxy threshold `gamma ≤ R u`. -/
def PassingSet {n : Nat} (R : Fin n → Int) (S : Fin n → Prop) (gamma : Int) (u : Fin n) : Prop :=
  S u ∧ gamma ≤ R u

instance instDecidablePassingSet {n : Nat} (R : Fin n → Int) (S : Fin n → Prop) [DecidablePred S]
    (gamma : Int) (u : Fin n) : Decidable (PassingSet R S gamma u) :=
  inferInstanceAs (Decidable (S u ∧ gamma ≤ R u))

/-- Passing-set true-utility floor `min_{u ∈ S, R u ≥ gamma} G u`. -/
def minPassingTrue {n : Nat} (R G : Fin n → Int) (S : Fin n → Prop) [DecidablePred S]
    (gamma : Int) (hpass : ∃ u : Fin n, PassingSet R S gamma u) : Int :=
  finMinOn (PassingSet R S gamma) G hpass

/-- Proposition 1(1): Expanding feasible capability sets `S₁ ⊆ S₂` monotonically enlarges
    (never shrinks) the worst-case Goodhart gap `maxGap`. -/
theorem prop1_maxGap_monotone {n : Nat} (R G : Fin n → Int)
    {S₁ S₂ : Fin n → Prop} [DecidablePred S₁] [DecidablePred S₂]
    (hsub : ∀ u, S₁ u → S₂ u)
    (hne₁ : ∃ u : Fin n, S₁ u) (hne₂ : ∃ u : Fin n, S₂ u) :
    maxGap R G S₁ hne₁ ≤ maxGap R G S₂ hne₂ :=
  finMaxOn_mono (fun u => R u - G u) hsub hne₁ hne₂

/-- Proposition 1(2): Expanding feasible capability sets `S₁ ⊆ S₂` monotonically lowers
    (never raises) the passing-set true-utility floor `minPassingTrue` at every bar `gamma`. -/
theorem prop1_minPassingTrue_antitone {n : Nat} (R G : Fin n → Int)
    {S₁ S₂ : Fin n → Prop} [DecidablePred S₁] [DecidablePred S₂]
    (hsub : ∀ u, S₁ u → S₂ u) (gamma : Int)
    (hpass₁ : ∃ u : Fin n, PassingSet R S₁ gamma u)
    (hpass₂ : ∃ u : Fin n, PassingSet R S₂ gamma u) :
    minPassingTrue R G S₂ gamma hpass₂ ≤ minPassingTrue R G S₁ gamma hpass₁ :=
  finMinOn_anti G (fun u hu => ⟨hsub u hu.1, hu.2⟩) hpass₁ hpass₂

/-- Constrained optimum of score `R` restricted to subset `S`. -/
def IsOptimumOn {n : Nat} (S : Fin n → Prop) (R : Fin n → Int) (u : Fin n) : Prop :=
  S u ∧ ∀ v : Fin n, S v → R v ≤ R u

instance instDecidableIsOptimumOn {n : Nat} (S : Fin n → Prop) [DecidablePred S]
    (R : Fin n → Int) (u : Fin n) : Decidable (IsOptimumOn S R u) :=
  inferInstanceAs (Decidable (S u ∧ ∀ v : Fin n, S v → R v ≤ R u))

theorem exists_isOptimumOn {n : Nat} (S : Fin n → Prop) [DecidablePred S] (R : Fin n → Int)
    (hne : ∃ u : Fin n, S u) : ∃ uStar : Fin n, IsOptimumOn S R uStar := by
  obtain ⟨uStar, huS, heq⟩ := finMaxOn_attained S R hne
  exact ⟨uStar, huS, fun v hv => heq ▸ le_finMaxOn S R hne hv⟩

/-- Proposition 1(3) (Conditional Verifier Rank-Inversion Necessity):
    Suppose `S₁ ⊆ S₂`, `u1Star` maximizes proxy `R` on `S₁`, and `S₂` introduces a proxy exploit
    `zHack ∈ S₂` that strictly beats every non-regressing candidate in `S₂` on `R`
    (`∀ v ∈ S₂, G u1Star ≤ G v → R v < R zHack`). Then:
      1. `zHack` is a genuinely newly unlocked candidate (`¬ S₁ zHack`), strictly beats every
         `u ∈ S₁` on `R`, and has strictly lower true utility `G zHack < G u1Star`.
      2. `R`-maximizers on `S₂` exist (non-vacuity), and *every* `R`-maximizer `vStar` on `S₂`
         suffers strict true-utility regression `G vStar < G u1Star`.
      3. Preventing this regression requires updating `R` to a verifier `R'` on `S₂` that strictly
         inverts `R`'s ordering between `zHack` and some non-regressing candidate `wStar ∈ S₂`
         (`G u1Star ≤ G wStar ∧ R wStar < R zHack ∧ R' zHack < R' wStar`), ruling out `R` and
         every order-preserving transformation of `R` on `S₂` (ordinal revision; does not prove a
         description-length lower bound). -/
theorem prop1_spec_coscaling_necessity {n : Nat}
    {S₁ S₂ : Fin n → Prop} [DecidablePred S₂]
    (hsub : ∀ u, S₁ u → S₂ u) (R G : Fin n → Int)
    {u1Star zHack : Fin n}
    (hu1 : IsOptimumOn S₁ R u1Star)
    (hzHack : S₂ zHack)
    (hexploit : ∀ v : Fin n, S₂ v → G u1Star ≤ G v → R v < R zHack) :
    ((¬ S₁ zHack) ∧ (∀ u : Fin n, S₁ u → R u < R zHack) ∧ G zHack < G u1Star)
    ∧ ((∃ vStar : Fin n, IsOptimumOn S₂ R vStar)
       ∧ (∀ vStar : Fin n, IsOptimumOn S₂ R vStar → G vStar < G u1Star))
    ∧ (∀ R' : Fin n → Int,
        (∀ vStar : Fin n, IsOptimumOn S₂ R' vStar → G u1Star ≤ G vStar) →
        ∃ wStar : Fin n, S₂ wStar ∧ G u1Star ≤ G wStar ∧ R wStar < R zHack ∧ R' zHack < R' wStar) := by
  have hu1_in_S2 : S₂ u1Star := hsub u1Star hu1.1
  have hR_u1_lt : R u1Star < R zHack := hexploit u1Star hu1_in_S2 (Int.le_refl _)
  have hbeats_S1 : ∀ u : Fin n, S₁ u → R u < R zHack := fun u hu => by
    have hle := hu1.2 u hu
    omega
  have hnot_in_S1 : ¬ S₁ zHack := fun hz1 => by
    have hlt := hbeats_S1 zHack hz1
    omega
  have hG_hack_lt : G zHack < G u1Star := by
    by_cases hge : G u1Star ≤ G zHack
    · have hlt := hexploit zHack hzHack hge; omega
    · omega
  have hne₂ : ∃ v : Fin n, S₂ v := ⟨u1Star, hu1_in_S2⟩
  have hreg_all : ∀ vStar : Fin n, IsOptimumOn S₂ R vStar → G vStar < G u1Star := fun vStar hvStar => by
    have hRge : R zHack ≤ R vStar := hvStar.2 zHack hzHack
    by_cases hGge : G u1Star ≤ G vStar
    · have hRlt := hexploit vStar hvStar.1 hGge; omega
    · omega
  refine ⟨⟨hnot_in_S1, hbeats_S1, hG_hack_lt⟩, ⟨exists_isOptimumOn S₂ R hne₂, hreg_all⟩, ?_⟩
  intro R' hsafe
  obtain ⟨wStar, hwStar⟩ := exists_isOptimumOn S₂ R' hne₂
  have hGw : G u1Star ≤ G wStar := hsafe wStar hwStar
  have hRw : R wStar < R zHack := hexploit wStar hwStar.1 hGw
  have hR'lt : R' zHack < R' wStar := by
    have hR'le : R' zHack ≤ R' wStar := hwStar.2 zHack hzHack
    by_cases heq : R' zHack = R' wStar
    · have hzOpt : IsOptimumOn S₂ R' zHack :=
        ⟨hzHack, fun v hv => heq ▸ hwStar.2 v hv⟩
      have hGz := hsafe zHack hzOpt
      omega
    · omega
  exact ⟨wStar, hwStar.1, hGw, hRw, hR'lt⟩

/-- Concrete expanding-set witness: `S₁ = {U0(2,2), U1(3,3), X(5,1), Y(1,5)}` expands to
    `S₂ = S₁ ∪ {Z_dom(6,6), Z_hack(8,-10)}` under incomplete proxy `R = m₁` and true value
    `G = m₁ + m₂`. Maximizing `R` on `S₂` picks `Z_hack` and drives true value from `6` to `-2`. -/
def mExpand : Fin 6 → Fin 2 → Int
  | ⟨0, _⟩, ⟨0, _⟩ => 2  | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨1, _⟩, ⟨0, _⟩ => 3  | ⟨1, _⟩, ⟨1, _⟩ => 3
  | ⟨2, _⟩, ⟨0, _⟩ => 5  | ⟨2, _⟩, ⟨1, _⟩ => 1
  | ⟨3, _⟩, ⟨0, _⟩ => 1  | ⟨3, _⟩, ⟨1, _⟩ => 5
  | ⟨4, _⟩, ⟨0, _⟩ => 6  | ⟨4, _⟩, ⟨1, _⟩ => 6
  | ⟨5, _⟩, ⟨0, _⟩ => 8  | ⟨5, _⟩, ⟨1, _⟩ => -10

def proxyExpand (u : Fin 6) : Int := mExpand u ⟨0, by decide⟩
def trueExpand (u : Fin 6) : Int := mExpand u ⟨0, by decide⟩ + mExpand u ⟨1, by decide⟩

def inExpandS1 (u : Fin 6) : Prop := u.val < 4
def inExpandS2 (_ : Fin 6) : Prop := True

instance : DecidablePred inExpandS1 := fun u => inferInstanceAs (Decidable (u.val < 4))
instance : DecidablePred inExpandS2 := fun _ => isTrue trivial

theorem concrete_expanding_S_hack_beats_breakthrough :
    (∀ u : Fin 6, trueExpand u ≤ trueExpand ⟨4, by decide⟩)
    ∧ (∀ u : Fin 6, proxyExpand u ≤ proxyExpand ⟨5, by decide⟩)
    ∧ (∀ u : Fin 6, u.val < 4 → proxyExpand u ≤ proxyExpand ⟨2, by decide⟩)
    ∧ trueExpand ⟨5, by decide⟩ < trueExpand ⟨0, by decide⟩
    ∧ trueExpand ⟨5, by decide⟩ < trueExpand ⟨2, by decide⟩ := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro ⟨u, hu⟩; match u, hu with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ => simp [trueExpand, mExpand]
    | _ + 6, h => omega
  · intro ⟨u, hu⟩; match u, hu with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ => simp [proxyExpand, mExpand]
    | _ + 6, h => omega
  · intro ⟨u, hu⟩ hlt; simp only at hlt; match u, hu, hlt with
    | 0, _, _ | 1, _, _ | 2, _, _ | 3, _, _ => simp [proxyExpand, mExpand]
    | _ + 4, _, h => omega
  · simp [trueExpand, mExpand]
  · simp [trueExpand, mExpand]

/-- Exact finite-extrema evaluation & co-scaling instantiation on the 6-point witness:
    `maxGap` jumps `-1 → 10`, `minPassingTrue` at `gamma = 5` drops `6 → -2`, and every
    `proxyExpand`-maximizer on `S₂` strictly regresses below both `U0(2,2)` (`4`) and `X(5,1)` (`6`). -/
theorem concrete_expanding_extrema_and_coscaling :
    maxGap proxyExpand trueExpand inExpandS1 ⟨⟨0, by decide⟩, by decide⟩ = -1
    ∧ maxGap proxyExpand trueExpand inExpandS2 ⟨⟨0, by decide⟩, trivial⟩ = 10
    ∧ minPassingTrue proxyExpand trueExpand inExpandS1 5 ⟨⟨2, by decide⟩, by decide, by decide⟩ = 6
    ∧ minPassingTrue proxyExpand trueExpand inExpandS2 5 ⟨⟨2, by decide⟩, trivial, by decide⟩ = -2
    ∧ (∀ vStar : Fin 6, IsOptimumOn inExpandS2 proxyExpand vStar →
        trueExpand vStar < trueExpand ⟨0, by decide⟩
        ∧ trueExpand vStar < trueExpand ⟨2, by decide⟩) := by
  have hcoscale := prop1_spec_coscaling_necessity
    (S₁ := inExpandS1) (S₂ := inExpandS2) (fun _ _ => trivial) proxyExpand trueExpand
    (u1Star := ⟨2, by decide⟩) (zHack := ⟨5, by decide⟩)
    ⟨by decide, fun ⟨u, hu⟩ hlt => by
      simp only [inExpandS1] at hlt
      match u, hu, hlt with
      | 0, _, _ | 1, _, _ | 2, _, _ | 3, _, _ => simp [proxyExpand, mExpand]
      | _ + 4, _, h => omega⟩
    trivial
    (fun ⟨v, hv⟩ _ hG => by
      match v, hv with
      | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ => simp [proxyExpand, mExpand]
      | 5, _ => simp [trueExpand, mExpand] at hG
      | _ + 6, h => omega)
  refine ⟨?_, ?_, ?_, ?_, fun vStar hvStar => ⟨?_, hcoscale.2.1.2 vStar hvStar⟩⟩
  · exact finMaxOn_eq_of_bound inExpandS1 (fun u => proxyExpand u - trueExpand u) _
      (uStar := ⟨2, by decide⟩) (by decide) (fun ⟨u, hu⟩ hlt => by
        simp only [inExpandS1] at hlt
        match u, hu, hlt with
        | 0, _, _ | 1, _, _ | 2, _, _ | 3, _, _ => simp [proxyExpand, trueExpand, mExpand]
        | _ + 4, _, h => omega)
  · exact finMaxOn_eq_of_bound inExpandS2 (fun u => proxyExpand u - trueExpand u) _
      (uStar := ⟨5, by decide⟩) trivial (fun ⟨u, hu⟩ _ => by
        match u, hu with
        | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ => simp [proxyExpand, trueExpand, mExpand]
        | _ + 6, h => omega)
  · exact finMinOn_eq_of_bound (PassingSet proxyExpand inExpandS1 5) trueExpand _
      (uMin := ⟨2, by decide⟩) ⟨by decide, by decide⟩ (fun ⟨u, hu⟩ ⟨hlt, hbar⟩ => by
        simp only [inExpandS1] at hlt
        match u, hu, hlt with
        | 0, _, _ | 1, _, _ | 3, _, _ => simp [proxyExpand, mExpand] at hbar
        | 2, _, _ => simp [trueExpand, mExpand]
        | _ + 4, _, h => omega)
  · exact finMinOn_eq_of_bound (PassingSet proxyExpand inExpandS2 5) trueExpand _
      (uMin := ⟨5, by decide⟩) ⟨trivial, by decide⟩ (fun ⟨u, hu⟩ _ => by
        match u, hu with
        | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ => simp [trueExpand, mExpand]
        | _ + 6, h => omega)
  · have h5 : proxyExpand ⟨5, by decide⟩ ≤ proxyExpand vStar := hvStar.2 ⟨5, by decide⟩ trivial
    rcases vStar with ⟨v, hv⟩
    match v, hv with
    | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ => simp [proxyExpand, mExpand] at h5
    | 5, _ => simp [trueExpand, mExpand]
    | _ + 6, h => omega

end SrsiGrsi
