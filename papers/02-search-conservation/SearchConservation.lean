/-
  SearchConservation.lean
  Zero-dependency Core Lean 4 formalization of the Two-Stroke External-Bit Conservation Law:
    1. Stochastic Blackwell / MAP Data-Processing Inequality (`markov_garbling_dpi`,
       `deterministic_garbling_dpi`)
    2. Master Two-Stroke Channel, Menu & Interactive Closed-Verifier Loop Law
       (`two_stroke_channel_menu_ceiling`, `two_stroke_uniform_ceiling`,
       `two_stroke_hit_le_total`, `interactive_loop_channel_ceiling`,
       `interactive_loop_uniform_ceiling`, `prompt_corridor_covering_bound`,
       `blind_search_k_queries_ceiling`)
    3. Exact Sharpness & Constructive Achievability Across Every `(r, K, C)`
       (`two_stroke_exact_saturation`, `two_stroke_external_full_hit`,
       `prompt_corridor_tight`)
    4. Verifiable-Inner-Loop Separation: Call-Counted Set-Valued Corridor Verification
       and Exponential Diagnostic-Oracle Speedup (`corridor_scan_verified`,
       `binary_search_exact_recovery`, `concrete_diagnostic_vs_blind`,
       `concrete_prompt_budget_insufficient`)

  Pinned toolchain: leanprover/lean4:v4.36.0 (see ./lean-toolchain).
  Checks cleanly with: `lean -DwarningAsError=true SearchConservation.lean`
  (zero external dependencies, zero `sorry`, zero `native_decide`, zero custom axioms;
  uses only standard constructive Lean 4 axioms `propext` and `Quot.sound`—not even
  `Classical.choice`).

  === SCOPE OF FORMALIZED THEOREMS ===

  What this Lean file DOES verify (exact discrete finite-set algebra):
    1. Stochastic & Deterministic Blackwell / MAP Data-Processing Inequality
       (`markov_garbling_dpi`, `deterministic_garbling_dpi`):
       Any stochastic post-processing kernel `P : Fin B → Fin Y → Nat` with constant row sum `D`
       (representing `Pr(Y = y | Z = z) = P z y / D`, independent of external target `j`) cannot
       increase Bayes-optimal (MAP) exact-hit weight:
         `∑_y max_j ∑_z P z y * w z j ≤ D * ∑_z max_j w z j`.
       Deterministic garbling `g : Fin B → Fin Y` is the exact `D = 1` specialization.
    2. Master Two-Stroke Channel & Menu Capacity Law (`two_stroke_channel_menu_ceiling`,
       `two_stroke_uniform_ceiling`, `two_stroke_hit_le_total`):
       Against `r` pairwise disjoint external target sets `Target j ⊆ Fin N` (`DisjointTargets`)
       with joint weight `w z j`: given internal state `z : Fin B`, internal randomness `s : Fin S`,
       an external outer-loop prompt channel `ext : Fin S → Fin B → Fin r → Fin K` (`log₂ K` bits,
       even if omniscient over `(s, z, j)`), and an inner loop returning a shortlist / Pareto menu
       of at most `C` candidates `menu : Fin S → Fin B → Fin K → Fin C → Fin N`:
         - General prior: `hitWeight ≤ S * K * C * ∑_z max_j w z j` (and `hitWeight ≤ totalWeight`).
         - Uniform residual preference (`w z j = w0 z`): `r * hitWeight ≤ K * C * totalWeight`
           (normalized hit rate `≤ min(1, K * C / r)` whenever `r, S ≥ 1` and `∑ w0 > 0`).
       Invariance under rich closed-verifier recursion (`interactive_loop_channel_ceiling`,
       `interactive_loop_uniform_ceiling`):
       Running any `T : Nat` rounds of adaptive inner-loop dialogue `runInteractiveLoop` with an
       arbitrarily rich closed diagnostic oracle `oracle : Fin S → Fin B → Fin N → Diag` (e.g.,
       Lean tactic states, execution traces, internal self-prompting) that does not read `j`
       obeys the exact same `S * K * C * ∑_z max_j w z j` and `K * C / r` ceilings.
       Corollaries: universal prompt-corridor covering `N ≤ K * C`
       (`prompt_corridor_covering_bound`) and non-adaptive `C`-query uniform blind search
       `≤ C` hits out of `N` (`blind_search_k_queries_ceiling`).
    3. Exact Sharpness (`two_stroke_exact_saturation`, `two_stroke_external_full_hit`,
       `prompt_corridor_tight`):
       Routed through the exact same `(ext, menu)` interface, whenever `r, K, C ≥ 1` and each
       `Target j` is nonempty, explicit constructions achieve exact hit weight
       `min r (K * C) * ∑_z w0 z` (100% whenever `r ≤ K * C`), and an explicit partition covers
       `N = K * C` targets with every corridor of exact cardinality `C`.
    4. Verifiable-Inner-Loop Separation (`corridor_scan_verified`,
       `binary_search_exact_recovery`, `concrete_diagnostic_vs_blind`,
       `concrete_prompt_budget_insufficient`):
       - Call-counted set-valued corridor verification: when `verify x = true ↔ Valid x`
         (allowing multiple valid proofs), scanning a list `L` inside `Corridor p` of length
         `≤ C` containing at least one valid element returns `(some x, calls)` with
         `Valid x ∧ Corridor p x ∧ calls ≤ C`.
       - Exponential diagnostic speedup: when the target `tStar : Fin (2 ^ d)` IS fixed inside
         a closed diagnostic oracle (`ltOracle m = true ↔ tStar.val < m`), adaptive binary search
         recovers every target with 100% certainty in exactly `d` calls—exponentially beating
         blind equality search (`d` vs. `2 ^ d`).

  What this Lean file does NOT formalize (treated in citations / companion paper):
    - Continuous probability measures, Shannon entropy `H`, or mutual information `I(X; Y)`.
    - Algorithmic Kolmogorov complexity `K(x)` or Levin's (1974) semimeasure conservation.
    - Computational hardness / `𝒱`-information bounds (Xu et al. 2020) or single-theorem
      proof complexity (e.g., Riemann Hypothesis).
    - Statement misformalization or kernel soundness bugs in real proof assistants.
-/

namespace SearchConservation

/-! ## 0. Minimal Finite-Sum and Counting Helpers (Zero Dependencies) -/

def finSum {n : Nat} (f : Fin n → Nat) : Nat :=
  match n with
  | 0 => 0
  | m + 1 => f ⟨m, Nat.lt_succ_self m⟩ + finSum (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

def finMax {n : Nat} (f : Fin n → Nat) : Nat :=
  match n with
  | 0 => 0
  | m + 1 => max (f ⟨m, Nat.lt_succ_self m⟩) (finMax (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))

def finCount {n : Nat} (P : Fin n → Prop) [DecidablePred P] : Nat :=
  finSum (fun i => if P i then 1 else 0)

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
  | zero => simp only [finSum, finSum_const, Nat.mul_zero]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ j), ← finSum_add]

theorem finMax_le_of_forall {n : Nat} (f : Fin n → Nat) (c : Nat) (h : ∀ i, f i ≤ c) :
    finMax f ≤ c := by
  induction n with
  | zero => exact Nat.zero_le c
  | succ m ih =>
    simp only [finMax]
    exact Nat.max_le.mpr ⟨h ⟨m, Nat.lt_succ_self m⟩,
      ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)⟩

theorem finMax_const {n : Nat} (c : Nat) : finMax (fun _ : Fin n => c) ≤ c :=
  finMax_le_of_forall _ c (fun _ => Nat.le_refl c)

theorem le_finMax {n : Nat} (f : Fin n → Nat) (i : Fin n) : f i ≤ finMax f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ m ih =>
    simp only [finMax]
    by_cases h : i.val = m
    · rw [show i = ⟨m, Nat.lt_succ_self m⟩ from Fin.ext h]
      exact Nat.le_max_left _ _
    · have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) h
      exact Nat.le_trans (ih (fun j => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨i.val, hlt⟩)
        (Nat.le_max_right _ _)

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

theorem finSum_eq_one_of_unique {n : Nat} (a : Fin n) :
    finSum (fun t : Fin n => if a = t then 1 else 0) = 1 := by
  induction n with
  | zero => exact Fin.elim0 a
  | succ m ih =>
    simp only [finSum]
    by_cases hlast : a.val = m
    · have ha : a = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext hlast
      have hrest : finSum (fun i : Fin m => if a = ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ then 1 else 0) = 0 := by
        have hle : finSum (fun i : Fin m => if a = ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ then 1 else 0)
            ≤ finSum (fun _ : Fin m => 0) :=
          finSum_le_finSum _ _ (fun i => by
            have hne : a ≠ ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := by
              intro heq
              have hv : a.val = i.val := congrArg Fin.val heq
              omega
            simp [hne])
        rw [finSum_const, Nat.mul_zero] at hle
        exact Nat.eq_zero_of_le_zero hle
      rw [hrest, ha]
      simp
    · have hne : a ≠ ⟨m, Nat.lt_succ_self m⟩ := fun heq => hlast (congrArg Fin.val heq)
      have halt : a.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp a.isLt) hlast
      have hsub : (fun i : Fin m => if a = ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ then 1 else 0)
          = (fun i : Fin m => if (⟨a.val, halt⟩ : Fin m) = i then 1 else 0) := by
        funext i
        split <;> split
        · rfl
        · rename_i h1 h2; exact False.elim (h2 (Fin.ext (congrArg (fun x : Fin (m + 1) => x.val) h1)))
        · rename_i h1 h2; exact False.elim (h1 (Fin.ext (congrArg (fun x : Fin m => x.val) h2)))
        · rfl
      simp only [hne, ite_false, Nat.zero_add, hsub]
      exact ih ⟨a.val, halt⟩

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
          have hval : i.val = m := congrArg Fin.val heq
          omega
        have hle := finSum_le_finSum
          (fun i : Fin m => if P ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ then w ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ else 0)
          (fun _ : Fin m => 0) (fun i => by simp [hall i])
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
          exact Fin.ext (congrArg (fun x : Fin (m + 1) => x.val) heq))
      exact Nat.le_trans hrec (Nat.le_max_right _ _)

theorem finSum_ite_lt {r k : Nat} (c : Nat) :
    finSum (fun j : Fin r => if j.val < k then c else 0) = min r k * c := by
  induction r with
  | zero => simp [finSum]
  | succ m ih =>
    simp only [finSum, ih]
    by_cases h : m < k
    · have h1 : min (m + 1) k = m + 1 := Nat.min_eq_left h
      have h2 : min m k = m := Nat.min_eq_left (Nat.le_of_lt h)
      simp only [h, ite_true, h1, h2, Nat.succ_mul, Nat.add_comm]
    · have h1 : min (m + 1) k = k := Nat.min_eq_right (by omega)
      have h2 : min m k = k := Nat.min_eq_right (by omega)
      simp only [h, ite_false, h1, h2, Nat.zero_add]

theorem finCount_interval {n a b : Nat} (hab : a ≤ b) :
    finCount (fun t : Fin n => a ≤ t.val ∧ t.val < b) = min n b - min n a := by
  unfold finCount
  induction n with
  | zero => simp [finSum]
  | succ m ih =>
    simp only [finSum, ih]
    by_cases h1 : m < a
    · have hnot : ¬ (a ≤ m ∧ m < b) := fun h => Nat.not_le_of_lt h1 h.1
      have hma : min m a = m := Nat.min_eq_left (Nat.le_of_lt h1)
      have hmb : min m b = m := Nat.min_eq_left (Nat.le_trans (Nat.le_of_lt h1) hab)
      have hm1a : min (m + 1) a = m + 1 := Nat.min_eq_left h1
      have hm1b : min (m + 1) b = m + 1 := Nat.min_eq_left (Nat.le_trans h1 hab)
      simp only [hnot, ite_false, hma, hmb, hm1a, hm1b]
      omega
    · have ham : a ≤ m := Nat.le_of_not_lt h1
      by_cases h2 : m < b
      · have hma : min m a = a := Nat.min_eq_right ham
        have hmb : min m b = m := Nat.min_eq_left (Nat.le_of_lt h2)
        have hm1a : min (m + 1) a = a := Nat.min_eq_right (Nat.le_trans ham (Nat.le_succ m))
        have hm1b : min (m + 1) b = m + 1 := Nat.min_eq_left h2
        simp only [ham, h2, and_self, ite_true, hma, hmb, hm1a, hm1b]
        omega
      · have hbm : b ≤ m := Nat.le_of_not_lt h2
        have hnot : ¬ (a ≤ m ∧ m < b) := fun h => h2 h.2
        have hma : min m a = a := Nat.min_eq_right ham
        have hmb : min m b = b := Nat.min_eq_right hbm
        have hm1a : min (m + 1) a = a := Nat.min_eq_right (Nat.le_trans ham (Nat.le_succ m))
        have hm1b : min (m + 1) b = b := Nat.min_eq_right (Nat.le_trans hbm (Nat.le_succ m))
        simp only [hnot, ite_false, hma, hmb, hm1a, hm1b]
        omega


/-! ## 1. Stochastic Blackwell / MAP Data-Processing Inequality -/

/-- Stochastic Blackwell / MAP Data-Processing Inequality (`markov_garbling_dpi`):
    Suppose `P : Fin B → Fin Y → Nat` is any integer Markov transition kernel with constant
    row sum `D` (`∀ z, ∑_y P z y = D`, representing `Pr(Y = y | Z = z) = P z y / D`,
    independent of hidden target `j`). Then observing the garbled / post-processed state `Y`
    cannot increase Bayes-optimal (MAP) exact-hit weight over observing `Z` directly:
      `∑_y max_j (∑_z P z y * w z j) ≤ D * ∑_z max_j w z j`. -/
theorem markov_garbling_dpi {B Y r D : Nat}
    (P : Fin B → Fin Y → Nat)
    (hrow : ∀ z : Fin B, finSum (fun y : Fin Y => P z y) = D)
    (w : Fin B → Fin r → Nat) :
    finSum (fun y : Fin Y => finMax (fun j : Fin r => finSum (fun z : Fin B => P z y * w z j)))
      ≤ D * finSum (fun z : Fin B => finMax (w z)) := by
  have hpoint : ∀ y : Fin Y,
      finMax (fun j : Fin r => finSum (fun z : Fin B => P z y * w z j))
        ≤ finSum (fun z : Fin B => P z y * finMax (w z)) := fun y =>
    finMax_le_of_forall _ _ (fun j =>
      finSum_le_finSum _ _ (fun z => Nat.mul_le_mul_left (P z y) (le_finMax (w z) j)))
  calc finSum (fun y : Fin Y => finMax (fun j : Fin r => finSum (fun z : Fin B => P z y * w z j)))
      ≤ finSum (fun y : Fin Y => finSum (fun z : Fin B => P z y * finMax (w z))) :=
        finSum_le_finSum _ _ hpoint
    _ = finSum (fun z : Fin B => finSum (fun y : Fin Y => P z y * finMax (w z))) :=
        finSum_comm _
    _ = finSum (fun z : Fin B => D * finMax (w z)) := by
        have heq : (fun z : Fin B => finSum (fun y : Fin Y => P z y * finMax (w z)))
            = (fun z : Fin B => D * finMax (w z)) := funext (fun z => by
          rw [finSum_mul_right, hrow z])
        rw [heq]
    _ = D * finSum (fun z : Fin B => finMax (w z)) := finSum_mul_left D _

/-- Deterministic Garbling / Compression DPI (`deterministic_garbling_dpi`):
    For any deterministic compression, summarization, or post-processing map `g : Fin B → Fin Y`
    (independent of `j`), Bayes-optimal exact-hit weight on `g z` cannot exceed that on `z`. -/
theorem deterministic_garbling_dpi {B Y r : Nat}
    (g : Fin B → Fin Y) (w : Fin B → Fin r → Nat) :
    finSum (fun y : Fin Y => finMax (fun j : Fin r =>
        finSum (fun z : Fin B => if g z = y then w z j else 0)))
      ≤ finSum (fun z : Fin B => finMax (w z)) := by
  let P : Fin B → Fin Y → Nat := fun z y => if g z = y then 1 else 0
  have hrow : ∀ z : Fin B, finSum (fun y : Fin Y => P z y) = 1 :=
    fun z => finSum_eq_one_of_unique (g z)
  have hdpi := markov_garbling_dpi P hrow w
  have hlhs : (fun y : Fin Y => finMax (fun j : Fin r =>
        finSum (fun z : Fin B => if g z = y then w z j else 0)))
      = (fun y : Fin Y => finMax (fun j : Fin r => finSum (fun z : Fin B => P z y * w z j))) := by
    funext y
    congr 1
    funext j
    congr 1
    funext z
    dsimp [P]
    split <;> simp
  rw [hlhs]
  simpa [Nat.one_mul] using hdpi


/-! ## 2. Master Two-Stroke Channel, Menu & Interactive Closed-Verifier Loop Law -/

/-- Pairwise disjoint external target sets (e.g., `r` mutually incompatible human tradeoff
    criteria that all pass automated inner-loop checks equally). -/
def DisjointTargets {N r : Nat} (Target : Fin r → Fin N → Prop) : Prop :=
  ∀ j₁ j₂ t, Target j₁ t → Target j₂ t → j₁ = j₂

/-- Master Two-Stroke Channel & Menu Capacity Law (`two_stroke_channel_menu_ceiling`):
    Suppose an AI has internal state `z : Fin B` and internal randomness `s : Fin S`.
    An outer-loop channel (even an omniscient human observing `(s, z, j)`) transmits an
    external prompt `ext s z j : Fin K` (at most `log₂ K` bits), and the inner loop outputs
    a shortlist / Pareto menu of at most `C` candidates `menu s z m : Fin C → Fin N`.
    Against pairwise disjoint external targets `Target j` with joint weight `w z j`:
      `hitWeight ≤ S * K * C * ∑_z max_j w z j`.
    Setting `K = 1, C = 1` recovers closed autonomous self-prompting; setting `C = 1, K = 2^b`
    quantifies external prompt steering (`≤ 2^b×`); setting `K = 1, C > 1` quantifies
    Pareto-menu deferral (`≤ C×`). -/
theorem two_stroke_channel_menu_ceiling {N r B S K C : Nat}
    (Target : Fin r → Fin N → Prop) [∀ j, DecidablePred (Target j)]
    (hdisj : DisjointTargets Target)
    (w : Fin B → Fin r → Nat)
    (ext : Fin S → Fin B → Fin r → Fin K)
    (menu : Fin S → Fin B → Fin K → Fin C → Fin N) :
    finSum (fun s : Fin S => finSum (fun z : Fin B => finSum (fun j : Fin r =>
        if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0)))
      ≤ S * K * C * finSum (fun z : Fin B => finMax (w z)) := by
  have hsz : ∀ (s : Fin S) (z : Fin B),
      finSum (fun j : Fin r =>
          if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0)
        ≤ K * C * finMax (w z) := fun s z => by
    have hpoint : ∀ j : Fin r,
        (if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0)
          ≤ finSum (fun m : Fin K => finSum (fun i : Fin C =>
              if Target j (menu s z m i) then w z j else 0)) := fun j => by
      by_cases hex : ∃ i : Fin C, Target j (menu s z (ext s z j) i)
      · simp only [hex, ite_true]
        rcases hex with ⟨i0, hi0⟩
        calc w z j
            = (if Target j (menu s z (ext s z j) i0) then w z j else 0) := by simp [hi0]
          _ ≤ finSum (fun i : Fin C => if Target j (menu s z (ext s z j) i) then w z j else 0) :=
              le_finSum (fun i : Fin C => if Target j (menu s z (ext s z j) i) then w z j else 0) i0
          _ ≤ finSum (fun m : Fin K => finSum (fun i : Fin C =>
                if Target j (menu s z m i) then w z j else 0)) :=
              le_finSum (fun m : Fin K => finSum (fun i : Fin C =>
                if Target j (menu s z m i) then w z j else 0)) (ext s z j)
      · simp [hex]
    calc finSum (fun j : Fin r =>
            if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0)
        ≤ finSum (fun j : Fin r => finSum (fun m : Fin K => finSum (fun i : Fin C =>
            if Target j (menu s z m i) then w z j else 0))) :=
          finSum_le_finSum _ _ hpoint
      _ = finSum (fun m : Fin K => finSum (fun j : Fin r => finSum (fun i : Fin C =>
            if Target j (menu s z m i) then w z j else 0))) :=
          finSum_comm _
      _ = finSum (fun m : Fin K => finSum (fun i : Fin C => finSum (fun j : Fin r =>
            if Target j (menu s z m i) then w z j else 0))) := by
          congr 1; funext m; exact finSum_comm _
      _ ≤ finSum (fun _ : Fin K => finSum (fun _ : Fin C => finMax (w z))) :=
          finSum_le_finSum _ _ (fun m =>
            finSum_le_finSum _ _ (fun i =>
              finSum_at_most_one_le_max
                (fun j => Target j (menu s z m i)) (w z)
                (fun j₁ j₂ h1 h2 => hdisj j₁ j₂ (menu s z m i) h1 h2)))
      _ = K * (C * finMax (w z)) := by
          have hi : (fun _ : Fin K => finSum (fun _ : Fin C => finMax (w z)))
              = (fun _ : Fin K => C * finMax (w z)) := funext (fun _ => finSum_const (finMax (w z)))
          rw [hi, finSum_const]
      _ = K * C * finMax (w z) := (Nat.mul_assoc K C (finMax (w z))).symm
  have hs : ∀ s : Fin S,
      finSum (fun z : Fin B => finSum (fun j : Fin r =>
          if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0))
        ≤ K * C * finSum (fun z : Fin B => finMax (w z)) := fun s => by
    calc finSum (fun z : Fin B => finSum (fun j : Fin r =>
            if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0))
        ≤ finSum (fun z : Fin B => K * C * finMax (w z)) := finSum_le_finSum _ _ (hsz s)
      _ = K * C * finSum (fun z : Fin B => finMax (w z)) := finSum_mul_left (K * C) _
  calc finSum (fun s : Fin S => finSum (fun z : Fin B => finSum (fun j : Fin r =>
          if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0)))
      ≤ finSum (fun _ : Fin S => K * C * finSum (fun z : Fin B => finMax (w z))) :=
        finSum_le_finSum _ _ hs
    _ = S * (K * C * finSum (fun z : Fin B => finMax (w z))) := finSum_const _
    _ = S * K * C * finSum (fun z : Fin B => finMax (w z)) := by
        rw [← Nat.mul_assoc, ← Nat.mul_assoc]

/-- Trivial upper cap: hit weight never exceeds total weight (`Pr(hit) ≤ 1`). -/
theorem two_stroke_hit_le_total {N r B S K C : Nat}
    (Target : Fin r → Fin N → Prop) [∀ j, DecidablePred (Target j)]
    (w : Fin B → Fin r → Nat)
    (ext : Fin S → Fin B → Fin r → Fin K)
    (menu : Fin S → Fin B → Fin K → Fin C → Fin N) :
    finSum (fun s : Fin S => finSum (fun z : Fin B => finSum (fun j : Fin r =>
        if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0)))
      ≤ S * finSum (fun z : Fin B => finSum (fun j : Fin r => w z j)) := by
  have hs : ∀ s : Fin S,
      finSum (fun z : Fin B => finSum (fun j : Fin r =>
          if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0))
        ≤ finSum (fun z : Fin B => finSum (fun j : Fin r => w z j)) := fun s =>
    finSum_le_finSum _ _ (fun z =>
      finSum_le_finSum _ _ (fun j => by
        split
        · exact Nat.le_refl _
        · exact Nat.zero_le _))
  calc finSum (fun s : Fin S => finSum (fun z : Fin B => finSum (fun j : Fin r =>
          if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w z j else 0)))
      ≤ finSum (fun _ : Fin S => finSum (fun z : Fin B => finSum (fun j : Fin r => w z j))) :=
        finSum_le_finSum _ _ hs
    _ = S * finSum (fun z : Fin B => finSum (fun j : Fin r => w z j)) := finSum_const _

/-- Uniform Residual-Preference Ceiling (`two_stroke_uniform_ceiling`):
    Whenever all `r` external targets have equal residual weight `w0 z` given internal state `z`,
      `r * hitWeight ≤ K * C * totalWeight`
    so the normalized hit probability obeys `Pr(hit) ≤ min(1, K * C / r)`
    (whenever `r, S ≥ 1` and `∑_z w0 z > 0`).
    Each extra bit of external prompt (`K → 2K`) at most doubles the exact-hit ceiling. -/
theorem two_stroke_uniform_ceiling {N r B S K C : Nat}
    (Target : Fin r → Fin N → Prop) [∀ j, DecidablePred (Target j)]
    (hdisj : DisjointTargets Target)
    (w0 : Fin B → Nat)
    (ext : Fin S → Fin B → Fin r → Fin K)
    (menu : Fin S → Fin B → Fin K → Fin C → Fin N) :
    r * finSum (fun s : Fin S => finSum (fun z : Fin B => finSum (fun j : Fin r =>
          if ∃ i : Fin C, Target j (menu s z (ext s z j) i) then w0 z else 0)))
      ≤ K * C * (S * finSum (fun z : Fin B => finSum (fun _ : Fin r => w0 z))) := by
  have h1 := two_stroke_channel_menu_ceiling Target hdisj (fun z _ => w0 z) ext menu
  have h2 : finSum (fun z : Fin B => finMax (fun _ : Fin r => w0 z)) ≤ finSum w0 :=
    finSum_le_finSum _ _ (fun z => finMax_const (w0 z))
  have h3 : finSum (fun z : Fin B => finSum (fun _ : Fin r => w0 z)) = r * finSum w0 := by
    have hi : (fun z : Fin B => finSum (fun _ : Fin r => w0 z)) = (fun z : Fin B => r * w0 z) :=
      funext (fun z => finSum_const (w0 z))
    rw [hi, finSum_mul_left]
  rw [h3]
  have hmul := Nat.mul_le_mul_left r (Nat.le_trans h1 (Nat.mul_le_mul_left (S * K * C) h2))
  have hrhs : r * (S * K * C * finSum w0) = K * C * (S * (r * finSum w0)) := by
    calc r * (S * K * C * finSum w0)
        = (S * K * C) * (r * finSum w0) := by
            rw [Nat.mul_left_comm]
      _ = (K * C * S) * (r * finSum w0) := by
            have hcomm : S * K * C = K * C * S := by
              rw [Nat.mul_assoc, Nat.mul_comm S (K * C)]
            rw [hcomm]
      _ = K * C * (S * (r * finSum w0)) := Nat.mul_assoc (K * C) S (r * finSum w0)
  rwa [hrhs] at hmul

/-- General `T`-round adaptive interactive inner loop with an arbitrarily rich closed
    diagnostic oracle `oracle : B → N → Diag` (e.g., Lean tactic states, compiler error
    traces, execution benchmarks, or internal self-critique) that does not read the
    external target `j`. -/
def runInteractiveLoop {B K N State Diag : Type}
    (init : B → K → State)
    (propose : State → N)
    (oracle : B → N → Diag)
    (update : State → Diag → State) : Nat → B → K → State
  | 0, z, m => init z m
  | t + 1, z, m =>
      let st := runInteractiveLoop init propose oracle update t z m
      update st (oracle z (propose st))

/-- Interactive Closed-Verifier Loop Conservation (`interactive_loop_channel_ceiling`):
    Running ANY number of adaptive rounds `T : Nat`, over ANY internal state space `State`
    and ANY rich diagnostic feedback type `Diag`, with ANY closed verifier/oracle
    `oracle : Fin S → Fin B → Fin N → Diag` independent of `j`, obeys the EXACT same
    channel–menu ceiling `S * K * C * ∑_z max_j w z j` as Theorem 2(a). -/
theorem interactive_loop_channel_ceiling {N r B S K C : Nat} {State Diag : Type}
    (Target : Fin r → Fin N → Prop) [∀ j, DecidablePred (Target j)]
    (hdisj : DisjointTargets Target)
    (w : Fin B → Fin r → Nat)
    (ext : Fin S → Fin B → Fin r → Fin K)
    (init : Fin S → Fin B → Fin K → State)
    (propose : Fin S → State → Fin N)
    (oracle : Fin S → Fin B → Fin N → Diag)
    (update : Fin S → State → Diag → State)
    (finalize : Fin S → State → Fin C → Fin N)
    (T : Nat) :
    finSum (fun s : Fin S => finSum (fun z : Fin B => finSum (fun j : Fin r =>
        if ∃ i : Fin C, Target j
            (finalize s (runInteractiveLoop (init s) (propose s) (oracle s) (update s) T z (ext s z j)) i)
        then w z j else 0)))
      ≤ S * K * C * finSum (fun z : Fin B => finMax (w z)) :=
  two_stroke_channel_menu_ceiling Target hdisj w ext
    (fun s z m i => finalize s (runInteractiveLoop (init s) (propose s) (oracle s) (update s) T z m) i)

/-- Uniform-Residual Ceiling for `T`-Round Adaptive Closed-Verifier Loops
    (`interactive_loop_uniform_ceiling`):
    In particular, for a closed autonomous single-output loop (`K = 1, C = 1`), no amount of
    self-prompting or closed-verifier diagnostics can raise hit probability above `1 / r`. -/
theorem interactive_loop_uniform_ceiling {N r B S K C : Nat} {State Diag : Type}
    (Target : Fin r → Fin N → Prop) [∀ j, DecidablePred (Target j)]
    (hdisj : DisjointTargets Target)
    (w0 : Fin B → Nat)
    (ext : Fin S → Fin B → Fin r → Fin K)
    (init : Fin S → Fin B → Fin K → State)
    (propose : Fin S → State → Fin N)
    (oracle : Fin S → Fin B → Fin N → Diag)
    (update : Fin S → State → Diag → State)
    (finalize : Fin S → State → Fin C → Fin N)
    (T : Nat) :
    r * finSum (fun s : Fin S => finSum (fun z : Fin B => finSum (fun j : Fin r =>
        if ∃ i : Fin C, Target j
            (finalize s (runInteractiveLoop (init s) (propose s) (oracle s) (update s) T z (ext s z j)) i)
        then w0 z else 0)))
      ≤ K * C * (S * finSum (fun z : Fin B => finSum (fun _ : Fin r => w0 z))) :=
  two_stroke_uniform_ceiling Target hdisj w0 ext
    (fun s z m i => finalize s (runInteractiveLoop (init s) (propose s) (oracle s) (update s) T z m) i)

/-- Corollary A — Universal Prompt–Corridor Covering Law (`prompt_corridor_covering_bound`):
    If `K` prompts each define a corridor of cardinality `≤ C` covering all `N` targets in `Fin N`,
    then `N ≤ K * C` (in bits: `log₂ K + log₂ C ≥ log₂ N` for `N, K, C ≥ 1`). -/
theorem prompt_corridor_covering_bound {N K C : Nat}
    (Corridor : Fin K → Fin N → Prop) [∀ p, DecidablePred (Corridor p)]
    (hcap : ∀ p : Fin K, finCount (Corridor p) ≤ C)
    (hcover : ∀ t : Fin N, ∃ p : Fin K, Corridor p t) :
    N ≤ K * C := by
  have hcov_num : ∀ t : Fin N,
      1 ≤ finSum (fun p : Fin K => if Corridor p t then 1 else 0) := fun t => by
    rcases hcover t with ⟨p0, hp0⟩
    calc 1 = (if Corridor p0 t then 1 else 0) := by simp [hp0]
      _ ≤ finSum (fun p : Fin K => if Corridor p t then 1 else 0) :=
          le_finSum (fun p : Fin K => if Corridor p t then 1 else 0) p0
  calc N = finSum (fun _ : Fin N => 1) := by rw [finSum_const, Nat.mul_one]
    _ ≤ finSum (fun t : Fin N => finSum (fun p : Fin K => if Corridor p t then 1 else 0)) :=
        finSum_le_finSum _ _ hcov_num
    _ = finSum (fun p : Fin K => finSum (fun t : Fin N => if Corridor p t then 1 else 0)) :=
        finSum_comm _
    _ ≤ finSum (fun _ : Fin K => C) := finSum_le_finSum _ _ hcap
    _ = K * C := finSum_const C

/-- Corollary B — Non-Adaptive `C`-Query Uniform Blind-Search Ceiling
    (`blind_search_k_queries_ceiling`):
    Direct `B = 1, S = 1, K = 1, r = N` specialization of `two_stroke_channel_menu_ceiling`:
    any fixed list of `C` candidate queries hits at most `C` targets in `Fin N`. -/
theorem blind_search_k_queries_ceiling {N C : Nat} (queries : Fin C → Fin N) :
    finCount (fun t : Fin N => ∃ i : Fin C, queries i = t) ≤ C := by
  have hdisj : DisjointTargets (fun j t : Fin N => j = t) :=
    fun _ _ _ h1 h2 => h1.trans h2.symm
  have hceil := two_stroke_channel_menu_ceiling (N := N) (r := N) (B := 1) (S := 1) (K := 1) (C := C)
    (fun j t => j = t) hdisj (fun _ _ => 1)
    (fun _ _ _ => ⟨0, Nat.zero_lt_one⟩)
    (fun _ _ _ i => queries i)
  have hlhs : finCount (fun t : Fin N => ∃ i : Fin C, queries i = t)
      = finSum (fun _ : Fin 1 => finSum (fun _ : Fin 1 => finSum (fun j : Fin N =>
          if ∃ i : Fin C, j = queries i then 1 else 0))) := by
    unfold finCount
    simp only [finSum, Nat.add_zero]
    congr 1; funext t
    have hiff : (∃ i : Fin C, queries i = t) ↔ (∃ i : Fin C, t = queries i) :=
      ⟨fun ⟨i, hi⟩ => ⟨i, hi.symm⟩, fun ⟨i, hi⟩ => ⟨i, hi.symm⟩⟩
    simp [hiff]
  have hrhs : 1 * 1 * C * finSum (fun _ : Fin 1 => finMax (fun _ : Fin N => 1)) ≤ C := by
    simp only [Nat.one_mul, finSum, Nat.add_zero]
    calc C * finMax (fun _ : Fin N => 1) ≤ C * 1 := Nat.mul_le_mul_left C (finMax_const 1)
      _ = C := Nat.mul_one C
  rw [hlhs]
  exact Nat.le_trans hceil hrhs


/-! ## 3. Exact Sharpness & Achievability Through the Same Channel Interface -/

private theorem nat_div_lt_of_lt_mul {n K C : Nat} (h : n < K * C) : n / C < K := by
  by_cases hlt : n / C < K
  · exact hlt
  · have hge : K ≤ n / C := Nat.le_of_not_lt hlt
    have hmul : K * C ≤ (n / C) * C := Nat.mul_le_mul_right C hge
    have hmod : (n / C) * C + n % C = n := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod n C
    omega

/-- Constructive outer-loop prompt encoder for `r` targets across a `K`-symbol prompt channel
    and `C`-slot menu: packs index `j < K * C` into `(j / C, j % C)`. -/
def optExt {r K C : Nat} (hK : 0 < K) (j : Fin r) : Fin K :=
  if h : j.val < K * C then
    ⟨j.val / C, nat_div_lt_of_lt_mul h⟩
  else
    ⟨0, hK⟩

/-- Constructive inner-loop menu decoder matching `optExt`: maps prompt `m : Fin K` and menu
    slot `i : Fin C` to representative `rep (m * C + i)`. -/
def optMenu {N r B K C : Nat} (hr : 0 < r) (rep : Fin r → Fin N)
    (_ : Fin B) (m : Fin K) (i : Fin C) : Fin N :=
  if h : m.val * C + i.val < r then rep ⟨m.val * C + i.val, h⟩ else rep ⟨0, hr⟩

private theorem optMenu_hits_iff {N r B K C : Nat}
    (hr : 0 < r) (hK : 0 < K) (hC : 0 < C)
    (Target : Fin r → Fin N → Prop) (hdisj : DisjointTargets Target)
    (rep : Fin r → Fin N) (hrep : ∀ j, Target j (rep j))
    (z : Fin B) (j : Fin r) :
    (∃ i : Fin C, Target j (optMenu hr rep z (optExt (C := C) hK j) i)) ↔ j.val < K * C := by
  constructor
  · intro ⟨i, hi⟩
    by_cases hlt : j.val < K * C
    · exact hlt
    · have hext : optExt (C := C) hK j = ⟨0, hK⟩ := by
        unfold optExt; simp [hlt]
      rw [hext] at hi
      unfold optMenu at hi
      have hile : i.val < r := by
        have h1 : i.val < C := i.isLt
        have h2 : C ≤ K * C := by
          calc C = 1 * C := (Nat.one_mul C).symm
            _ ≤ K * C := Nat.mul_le_mul_right C hK
        omega
      have h0i : 0 * C + i.val < r := by simpa using hile
      simp only [h0i, dite_true] at hi
      have heq := hdisj j ⟨0 * C + i.val, h0i⟩ _ hi (hrep ⟨0 * C + i.val, h0i⟩)
      have hval : j.val = 0 * C + i.val := congrArg Fin.val heq
      have h1 : i.val < C := i.isLt
      have h2 : C ≤ K * C := by
        calc C = 1 * C := (Nat.one_mul C).symm
          _ ≤ K * C := Nat.mul_le_mul_right C hK
      omega
  · intro hlt
    refine ⟨⟨j.val % C, Nat.mod_lt j.val hC⟩, ?_⟩
    have hext : optExt (C := C) hK j = ⟨j.val / C, nat_div_lt_of_lt_mul hlt⟩ := by
      unfold optExt; simp [hlt]
    rw [hext]
    unfold optMenu
    have hrecon : (j.val / C) * C + j.val % C = j.val := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod j.val C
    have hlt_r : (j.val / C) * C + j.val % C < r := by rw [hrecon]; exact j.isLt
    simp only [hlt_r, dite_true]
    have hfin : (⟨(j.val / C) * C + j.val % C, hlt_r⟩ : Fin r) = j := Fin.ext hrecon
    rw [hfin]
    exact hrep j

/-- Exact Saturation Across Every `(r, K, C)` (`two_stroke_exact_saturation`):
    Routed through the exact same `(ext, menu)` channel interface of Theorem 2, whenever
    `r, K, C ≥ 1` and each target set `Target j` is nonempty, `optExt` and `optMenu` achieve
    EXACT hit weight `min r (K * C) * ∑_z w0 z` under uniform residual weight `w0` —
    proving that `Pr(hit) ≤ min(1, K * C / r)` is sharp at every single `(r, K, C)`. -/
theorem two_stroke_exact_saturation {N r B K C : Nat}
    (hr : 0 < r) (hK : 0 < K) (hC : 0 < C)
    (Target : Fin r → Fin N → Prop) [∀ j, DecidablePred (Target j)]
    (hdisj : DisjointTargets Target)
    (rep : Fin r → Fin N) (hrep : ∀ j, Target j (rep j))
    (w0 : Fin B → Nat) :
    finSum (fun z : Fin B => finSum (fun j : Fin r =>
        if ∃ i : Fin C, Target j (optMenu hr rep z (optExt (C := C) hK j) i) then w0 z else 0))
      = min r (K * C) * finSum w0 := by
  have hinner : ∀ z : Fin B,
      finSum (fun j : Fin r =>
          if ∃ i : Fin C, Target j (optMenu hr rep z (optExt (C := C) hK j) i) then w0 z else 0)
        = min r (K * C) * w0 z := fun z => by
    have hfun : (fun j : Fin r =>
          if ∃ i : Fin C, Target j (optMenu hr rep z (optExt (C := C) hK j) i) then w0 z else 0)
        = (fun j : Fin r => if j.val < K * C then w0 z else 0) := by
      funext j
      have hiff := optMenu_hits_iff hr hK hC Target hdisj rep hrep z j
      split <;> split
      · rfl
      · rename_i h1 h2; exact False.elim (h2 (hiff.mp h1))
      · rename_i h1 h2; exact False.elim (h1 (hiff.mpr h2))
      · rfl
    rw [hfun, finSum_ite_lt]
  have houter : (fun z : Fin B => finSum (fun j : Fin r =>
        if ∃ i : Fin C, Target j (optMenu hr rep z (optExt (C := C) hK j) i) then w0 z else 0))
      = (fun z : Fin B => min r (K * C) * w0 z) := funext hinner
  rw [houter, finSum_mul_left]

/-- Exact 100% Recovery Above Channel Capacity (`two_stroke_external_full_hit`):
    For ANY joint weight `w z j`, as soon as `r ≤ K * C` (in particular, `C = 1` with `K ≥ r`
    external prompt symbols), `(optExt, optMenu)` routed through the exact same channel
    interface achieves 100% of total weight. -/
theorem two_stroke_external_full_hit {N r B K C : Nat}
    (hr : 0 < r) (hK : 0 < K) (hC : 0 < C) (hcap : r ≤ K * C)
    (Target : Fin r → Fin N → Prop) [∀ j, DecidablePred (Target j)]
    (hdisj : DisjointTargets Target)
    (rep : Fin r → Fin N) (hrep : ∀ j, Target j (rep j))
    (w : Fin B → Fin r → Nat) :
    finSum (fun z : Fin B => finSum (fun j : Fin r =>
        if ∃ i : Fin C, Target j (optMenu hr rep z (optExt (C := C) hK j) i) then w z j else 0))
      = finSum (fun z : Fin B => finSum (fun j : Fin r => w z j)) := by
  congr 1; funext z; congr 1; funext j
  have hlt : j.val < K * C := Nat.lt_of_lt_of_le j.isLt hcap
  have hhit : ∃ i : Fin C, Target j (optMenu hr rep z (optExt (C := C) hK j) i) :=
    (optMenu_hits_iff hr hK hC Target hdisj rep hrep z j).mpr hlt
  split
  · rfl
  · rename_i hneg; exact False.elim (hneg hhit)

/-- Exact Tightness of `N ≤ K * C` (`prompt_corridor_tight`):
    For every `K, C : Nat`, the contiguous block partition covers all `K * C` targets with
    every corridor having EXACT cardinality `C`. -/
theorem prompt_corridor_tight (K C : Nat) :
    let Corridor : Fin K → Fin (K * C) → Prop :=
      fun p t => p.val * C ≤ t.val ∧ t.val < (p.val + 1) * C
    (∀ p : Fin K, finCount (Corridor p) = C) ∧
    (∀ t : Fin (K * C), ∃ p : Fin K, Corridor p t) := by
  dsimp only
  constructor
  · intro p
    have hab : p.val * C ≤ (p.val + 1) * C := Nat.mul_le_mul_right C (Nat.le_succ p.val)
    rw [finCount_interval hab]
    have hupper : (p.val + 1) * C ≤ K * C := Nat.mul_le_mul_right C p.isLt
    have hlower : p.val * C ≤ K * C := Nat.le_trans hab hupper
    rw [Nat.min_eq_right hupper, Nat.min_eq_right hlower, Nat.succ_mul]
    omega
  · intro t
    have hCpos : 0 < C := by
      cases C with
      | zero => exact False.elim (Nat.not_lt_zero t.val (by simpa using t.isLt))
      | succ c => exact Nat.zero_lt_succ c
    have hp : t.val / C < K := nat_div_lt_of_lt_mul t.isLt
    refine ⟨⟨t.val / C, hp⟩, ?_, ?_⟩
    · dsimp only
      have hmod := Nat.div_add_mod t.val C
      rw [Nat.mul_comm] at hmod
      omega
    · dsimp only
      have hmod := Nat.div_add_mod t.val C
      have hrem := Nat.mod_lt t.val hCpos
      rw [Nat.mul_comm] at hmod
      rw [Nat.succ_mul]
      omega


/-! ## 4. Verifiable-Inner-Loop Separation: Closed Verifiers When Target Is Fixed -/

/-- Call-counted sequential verifier scan returning `(foundCandidate, verifierCallsMade)`. -/
def scanWithCount {N : Nat} (verify : Fin N → Bool) : List (Fin N) → Option (Fin N) × Nat
  | [] => (none, 0)
  | x :: xs =>
      if verify x then (some x, 1)
      else
        let res := scanWithCount verify xs
        (res.1, res.2 + 1)

private theorem corridor_scan_verified_aux {N K : Nat}
    (Corridor : Fin K → Fin N → Prop)
    (Valid : Fin N → Prop)
    (verify : Fin N → Bool)
    (hspec : ∀ x : Fin N, verify x = true ↔ Valid x)
    (p : Fin K) (L : List (Fin N))
    (hcorr : ∀ x ∈ L, Corridor p x)
    (hex : ∃ x ∈ L, Valid x) :
    ∃ x : Fin N, ∃ calls : Nat,
      scanWithCount verify L = (some x, calls) ∧ Valid x ∧ Corridor p x ∧ calls ≤ L.length := by
  induction L with
  | nil =>
    rcases hex with ⟨_, hmem, _⟩
    cases hmem
  | cons a xs ih =>
    simp only [scanWithCount]
    cases hv : verify a with
    | true =>
      refine ⟨a, 1, by simp, (hspec a).mp hv, hcorr a (List.mem_cons_self ..), ?_⟩
      simp
    | false =>
      have hna : ¬ Valid a := fun hva => by
        have ht := (hspec a).mpr hva
        rw [hv] at ht
        cases ht
      have hex_xs : ∃ y ∈ xs, Valid y := by
        rcases hex with ⟨y, hmem, hvy⟩
        cases hmem with
        | head => exact False.elim (hna hvy)
        | tail _ htail => exact ⟨y, htail, hvy⟩
      have hcorr_xs : ∀ y ∈ xs, Corridor p y :=
        fun y hy => hcorr y (List.mem_cons_of_mem a hy)
      rcases ih hcorr_xs hex_xs with ⟨x, calls, hscan, hvx, hcx, hle⟩
      refine ⟨x, calls + 1, ?_, hvx, hcx, ?_⟩
      · simp [hscan]
      · simp only [List.length_cons]
        omega

/-- Call-Counted, Set-Valued Corridor Verification (`corridor_scan_verified`):
    Suppose `Valid : Fin N → Prop` admits potentially multiple valid solutions, `verify` is
    sound and complete for `Valid`, and outer-loop prompt `p : Fin K` yields a candidate list
    `L` of length `≤ C` inside `Corridor p` containing at least one valid solution.
    Then `scanWithCount verify L` returns `(some x, calls)` with `Valid x`, `Corridor p x`,
    and `calls ≤ C`. -/
theorem corridor_scan_verified {N K C : Nat}
    (Corridor : Fin K → Fin N → Prop)
    (Valid : Fin N → Prop)
    (verify : Fin N → Bool)
    (hspec : ∀ x : Fin N, verify x = true ↔ Valid x)
    (p : Fin K) (L : List (Fin N))
    (hcorr : ∀ x ∈ L, Corridor p x)
    (hlen : L.length ≤ C)
    (hex : ∃ x ∈ L, Valid x) :
    ∃ x : Fin N, ∃ calls : Nat,
      scanWithCount verify L = (some x, calls) ∧ Valid x ∧ Corridor p x ∧ calls ≤ C := by
  rcases corridor_scan_verified_aux Corridor Valid verify hspec p L hcorr hex with
    ⟨x, calls, hscan, hvx, hcx, hle⟩
  exact ⟨x, calls, hscan, hvx, hcx, Nat.le_trans hle hlen⟩

/-- Call-counted adaptive binary search over an interval `[lo, lo + 2^d)` using a rich
    closed diagnostic oracle `ltOracle m = true ↔ tStar < m`. -/
def binarySearchWithCount (ltOracle : Nat → Bool) : Nat → Nat → Nat × Nat
  | 0, lo => (lo, 0)
  | d + 1, lo =>
      let mid := lo + 2 ^ d
      let res :=
        if ltOracle mid then binarySearchWithCount ltOracle d lo
        else binarySearchWithCount ltOracle d mid
      (res.1, res.2 + 1)

private theorem binary_search_interval_exact
    (ltOracle : Nat → Bool) (tVal : Nat)
    (horacle : ∀ m : Nat, ltOracle m = true ↔ tVal < m) :
    ∀ (d lo : Nat), lo ≤ tVal → tVal < lo + 2 ^ d →
      binarySearchWithCount ltOracle d lo = (tVal, d) := by
  intro d
  induction d with
  | zero =>
    intro lo hlo hhi
    simp only [binarySearchWithCount]
    have hpow : (2 : Nat) ^ 0 = 1 := rfl
    have heq : lo = tVal := by omega
    rw [heq]
  | succ k ih =>
    intro lo hlo hhi
    simp only [binarySearchWithCount]
    have hpow : (2 : Nat) ^ (k + 1) = 2 ^ k + 2 ^ k := by
      rw [Nat.pow_succ, Nat.mul_two]
    cases hc : ltOracle (lo + 2 ^ k) with
    | true =>
      have hlt : tVal < lo + 2 ^ k := (horacle (lo + 2 ^ k)).mp hc
      have hrec := ih lo hlo hlt
      simp [hrec]
    | false =>
      have hge : lo + 2 ^ k ≤ tVal := by
        by_cases hlt : tVal < lo + 2 ^ k
        · have ht := (horacle (lo + 2 ^ k)).mpr hlt
          rw [hc] at ht
          cases ht
        · omega
      have hhi' : tVal < (lo + 2 ^ k) + 2 ^ k := by omega
      have hrec := ih (lo + 2 ^ k) hge hhi'
      simp [hrec]

/-- Exponential Diagnostic-Oracle Speedup Inside a Closed Verifier
    (`binary_search_exact_recovery`):
    When the target `tStar : Fin (2 ^ d)` IS fixed inside a closed diagnostic oracle returning
    comparison feedback (`ltOracle m = true ↔ tStar.val < m`), adaptive search recovers EVERY
    target with 100% certainty in EXACTLY `d = log₂ N` verifier calls—exponentially beating
    blind equality search (`d` vs. `2 ^ d`), even though Theorem 2(c) proves the exact same
    rich closed feedback yields zero gain against an external target `j`. -/
theorem binary_search_exact_recovery {d : Nat}
    (tStar : Fin (2 ^ d)) (ltOracle : Nat → Bool)
    (horacle : ∀ m : Nat, ltOracle m = true ↔ tStar.val < m) :
    binarySearchWithCount ltOracle d 0 = (tStar.val, d) :=
  binary_search_interval_exact ltOracle tStar.val horacle d 0 (Nat.zero_le _) (by simp)


/-! ## 5. Concrete Numerical Witnesses & Exhaustive Axiom Audit -/

/-- Concrete impossibility witness: `K = 500` prompts of corridor size `≤ 1,000` cannot cover
    `N = 1,000,000` distinct targets (`500 * 1,000 < 1,000,000`). -/
theorem concrete_prompt_budget_insufficient
    (Corridor : Fin 500 → Fin 1000000 → Prop) [∀ p, DecidablePred (Corridor p)]
    (hcap : ∀ p : Fin 500, finCount (Corridor p) ≤ 1000) :
    ¬ (∀ t : Fin 1000000, ∃ p : Fin 500, Corridor p t) := by
  intro hcover
  have hle := prompt_corridor_covering_bound Corridor hcap hcover
  omega

/-- Concrete exponential separation over `N = 2^20 = 1,048,576`:
    (1) Rich closed diagnostic feedback recovers EVERY target in exactly 20 calls;
    (2) Blind non-adaptive search with 20 queries hits at most 20 of 1,048,576 targets. -/
theorem concrete_diagnostic_vs_blind
    (tStar : Fin (2 ^ 20)) (ltOracle : Nat → Bool)
    (horacle : ∀ m : Nat, ltOracle m = true ↔ tStar.val < m)
    (queries : Fin 20 → Fin (2 ^ 20)) :
    binarySearchWithCount ltOracle 20 0 = (tStar.val, 20) ∧
    finCount (fun t : Fin (2 ^ 20) => ∃ i : Fin 20, queries i = t) ≤ 20 :=
  ⟨binary_search_exact_recovery tStar ltOracle horacle, blind_search_k_queries_ceiling queries⟩

end SearchConservation

/-! ## Exhaustive Axiom Verification (All Public Theorems & Corollaries) -/
#print axioms SearchConservation.markov_garbling_dpi
#print axioms SearchConservation.deterministic_garbling_dpi
#print axioms SearchConservation.two_stroke_channel_menu_ceiling
#print axioms SearchConservation.two_stroke_hit_le_total
#print axioms SearchConservation.two_stroke_uniform_ceiling
#print axioms SearchConservation.interactive_loop_channel_ceiling
#print axioms SearchConservation.interactive_loop_uniform_ceiling
#print axioms SearchConservation.prompt_corridor_covering_bound
#print axioms SearchConservation.blind_search_k_queries_ceiling
#print axioms SearchConservation.two_stroke_exact_saturation
#print axioms SearchConservation.two_stroke_external_full_hit
#print axioms SearchConservation.prompt_corridor_tight
#print axioms SearchConservation.corridor_scan_verified
#print axioms SearchConservation.binary_search_exact_recovery
#print axioms SearchConservation.concrete_prompt_budget_insufficient
#print axioms SearchConservation.concrete_diagnostic_vs_blind
