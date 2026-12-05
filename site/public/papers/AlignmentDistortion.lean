/-
  AlignmentDistortion.lean
  Zero-dependency Core Lean 4 formalization for Working Paper III:
    "Alignment as a Lossy Distortion Function: Two-Scalar Rate–Distortion,
     Logarithmic Loophole Capture, KL-Leashed Schemers, and Empirical RLHF Evidence"
    (05-alignment-as-distortion.md).

  Pinned toolchain: leanprover/lean4:v4.36.0 (see ./lean-toolchain).
  Checks cleanly with: `lean -DwarningAsError=true AlignmentDistortion.lean`
  (zero external dependencies, zero `sorry`, zero `native_decide`, zero custom axioms;
  uses only standard constructive Lean 4 axioms `propext` and `Quot.sound`—not even
  `Classical.choice`).

  === SCOPE OF FORMALIZED THEOREMS ===

  What this Lean file DOES verify (exact discrete finite-set algebra):
    1. Two-Scalar Separation — Pure Lossiness (`γ = 0`) Preserves Optimal Convergence:
       - `conservative_coarsening_zero_collapse`: Whenever every proxy minimizer on `supp(pi0)`
         is truly optimal (even if `dHat` arbitrarily coarsens/blurs suboptimal states, losing
         bits among them), discrete Gibbs tilting `pi0(x) * B^(t * (M - dHat x))` crushes ALL
         non-optimal mass below `1 / K` for every `t ≥ t₀` (zero collapse under unbounded pressure).
       - `monotone_distortion_preserves_optima`: Any strictly increasing distortion re-scaling
         `dHat = f ∘ dTrue` preserves exact optima on `supp(pi0)` and converges with zero collapse.
       - `flat_tie_preserves_prior_odds` and `flat_tie_basin_bounds_bad_share`: Exact flat ties
         (`γ = 0`) preserve pointwise prior odds and subset ratios inside any level set `M` for
         every `t : Nat`, preventing any bad tie-subset `A ⊆ M` from exceeding its conditional
         prior share `pi0(A) / pi0(M)` under exact Gibbs tilting.
    2. Upward Loophole Capture (`γ > 0`) vs. Passive Forward Sampling (`Ω(1/δ)`):
       - `loophole_odds_ratio_amplification`: Exact integer Boltzmann odds-ratio amplification
         `pi0(A) * B^(t * γ) * W_t(G) ≤ pi0(G) * W_t(A)` whenever loophole pocket `A` beats
         competing subset `G` on `dHat` by margin `γ`.
       - `loophole_crosses_parity_logarithmic` & `loophole_exceeds_any_threshold`: A pocket `A`
         of rarity exponent `k` (`pi0(¬A) < pi0(A) * B^k`, i.e., `k ≈ log_B((1-δ)/δ)`) crosses
         strict `> 50%` capture at `k ≤ t * γ` (logarithmic pressure `O((1/γ) log(1/δ))`) and
         exceeds any dominance ratio `K / (K + 1)` as pressure grows.
       - `reanchor_gibbs_telescopes` & `reanchor_loophole_crosses_parity_logarithmic`: Self-contained
         fixed-proxy re-anchoring telescopes across `T` generations, crossing 50% capture in
         `k ≤ T * step * γ` generations.
       - `passive_iid_miss_weight_exact`, `passive_sampling_bernoulli_lower_bound`,
         `passive_sampling_needs_omega_inv_delta`, `passive_sampling_miss_exceeds_ratio`:
         Exact product-space miss probability `(1 - δ)^m` across `m` i.i.d. passive forward
         draws on `pi0`, proving that `m < 1 / (2δ)` checks miss `A` with probability `> 50%`
         (and `m < 1 / (Mδ)` checks miss `A` with probability `> 1 - 1/M`), so passive detection
         requires `Ω(1/δ)` samples.
    3. Exact Shannon KL-Leash Coherence-vs.-Intent Separation (`δ_fry ≪ δ_coh`):
       - Constructive zero-dependency proofs of unweighted integer AM–GM (`list_am_gm`) and the
         full discrete Log-Sum Inequality (`nat_log_sum_ineq`).
       - Exact integer Shannon KL predicate `ShannonKLLe pi0 q B kappa` encoding
         `D_KL(q/Q || pi0/Z0) ≤ kappa * ln B` without floating-point or real analysis.
       - `shannon_kl_event_dpi`: Exact binary-event KL Data-Processing Inequality.
       - `kl_leash_bans_full_concentration` & `kl_leash_caps_low_prior_mass`: If `log_B(1/δ_S) > κ`,
         no KL-leashed policy can concentrate on `S`, and its mass obeys the exact non-asymptotic
         bound `Z0^p ≤ (2 * B^κ)^Q * d_S^p` (i.e., `π(S) ≤ (κ + log_B 2) / log_B(1/δ_S)`).
       - `kl_leash_permits_coherent_loophole`: If `log_B(1/δ_coh) ≤ κ`, the conditional policy
         putting 100% mass on `Coh` lies strictly inside the exact Shannon KL leash.
       - `kl_leash_coherence_vs_intent_separation`: Simultaneous three-way separation proving
         a single KL leash `κ` bans/caps low-prior incoherent deep-frying (`Fry`), permits 100%
         concentration on high-prior coherent loopholes (`Coh`), AND simultaneously bans/caps
         novel out-of-distribution capabilities (`Move37`) outside `pi0`.
    4. Concrete Witnesses:
       - `concrete_conservative_vs_inverted`: Conservative coarsening `(0,1,2) → (0,2,2)`,
         zero-conditional-entropy inverted bijection `(0,1) → (1,0)` counterexample, and flat tie.
       - `concrete_forward_vs_backward_gap`: At `δ = 2^(-30)`, `γ = 1`, backward Gibbs tilting
         crosses `> 50%` in `t = 30` steps while `500,000,000` passive forward draws still miss
         with probability `> 50%`.
       - `concrete_kl_leash_three_way_separation`: At `Z0 = 2^40`, `κ = 10` bits, `δ_fry = 2^(-40)`,
         `δ_M37 = 2^(-40)`, `δ_coh = 2^(-10)`: `Fry` and `Move37` are capped at `≤ 11/40` (`< 1/3`)
         and banned from full concentration while `Coh` achieves 100% mass inside the 10-bit leash.

  What this Lean file does NOT formalize (treated analytically or empirically in
  05-alignment-as-distortion.md and the linked experiments):
    - Continuous probability spaces, differential entropy, or real-valued Shannon R(D) curves.
    - Neural-network training dynamics (SGD, LoRA GRPO clipping, VAE reconstruction landscapes).
    - Empirical measurements on Pythia-410M/2.8B, BirdMicroVAE, 3D Forest Rovers, or 15-the-lagoon.
    - Any claim that a real-world proxy is guaranteed to contain an upward loophole on every task
      (lossless formal verifiers have `dHat = dTrue` and `γ = 0`).
-/

namespace AlignmentDistortion

/-! ## 0. Minimal Finite-Sum, Finite-Product, AM–GM, and Log-Sum Helpers -/

def finSum {n : Nat} (f : Fin n → Nat) : Nat :=
  match n with
  | 0 => 0
  | m + 1 => f ⟨m, Nat.lt_succ_self m⟩ + finSum (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

def finProd {n : Nat} (f : Fin n → Nat) : Nat :=
  match n with
  | 0 => 1
  | m + 1 => f ⟨m, Nat.lt_succ_self m⟩ * finProd (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

def finMax {n : Nat} (f : Fin n → Nat) : Nat :=
  match n with
  | 0 => 0
  | m + 1 => max (f ⟨m, Nat.lt_succ_self m⟩) (finMax (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))

def subsetWeight {n : Nat} (w : Fin n → Nat) (P : Fin n → Prop) [DecidablePred P] : Nat :=
  finSum (fun i => if P i then w i else 0)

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

theorem finSum_pos_exists {n : Nat} (f : Fin n → Nat) (hpos : 0 < finSum f) :
    ∃ i : Fin n, 1 ≤ f i := by
  induction n with
  | zero => simp [finSum] at hpos
  | succ m ih =>
    simp only [finSum] at hpos
    by_cases hlast : 1 ≤ f ⟨m, Nat.lt_succ_self m⟩
    · exact ⟨⟨m, Nat.lt_succ_self m⟩, hlast⟩
    · have h0 : f ⟨m, Nat.lt_succ_self m⟩ = 0 := by omega
      have hrest : 0 < finSum (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) := by omega
      obtain ⟨j, hj⟩ := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) hrest
      exact ⟨⟨j.val, Nat.lt_succ_of_lt j.isLt⟩, hj⟩

theorem le_finMax {n : Nat} (f : Fin n → Nat) (i : Fin n) : f i ≤ finMax f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ m ih =>
    simp only [finMax]
    by_cases h : i.val = m
    · rw [show i = ⟨m, Nat.lt_succ_self m⟩ from Fin.ext h]; exact Nat.le_max_left _ _
    · have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) h
      exact Nat.le_trans (ih (fun j => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨i.val, hlt⟩)
        (Nat.le_max_right _ _)

theorem subsetWeight_add_compl {n : Nat} (w : Fin n → Nat) (P : Fin n → Prop) [DecidablePred P] :
    subsetWeight w P + subsetWeight w (fun x => ¬ P x) = finSum w := by
  simp only [subsetWeight, ← finSum_add]
  congr 1
  funext x
  by_cases h : P x <;> simp [h]

theorem subsetWeight_le_finSum {n : Nat} (w : Fin n → Nat) (P : Fin n → Prop) [DecidablePred P] :
    subsetWeight w P ≤ finSum w := by
  have h := subsetWeight_add_compl w P
  omega

theorem subsetWeight_zero_of_forall {n : Nat} (w : Fin n → Nat) (P : Fin n → Prop) [DecidablePred P]
    (h : ∀ x, P x → w x = 0) : subsetWeight w P = 0 := by
  have hle : subsetWeight w P ≤ finSum (fun _ : Fin n => 0) :=
    finSum_le_finSum _ _ (fun x => by
      by_cases hx : P x
      · simp [hx, h x hx]
      · simp [hx])
  rw [finSum_const, Nat.mul_zero] at hle
  exact Nat.eq_zero_of_le_zero hle

theorem finProd_mul {n : Nat} (f g : Fin n → Nat) :
    finProd (fun i => f i * g i) = finProd f * finProd g := by
  induction n with
  | zero => simp [finProd]
  | succ m ih =>
    simp only [finProd, ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
                           (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    ac_rfl

theorem finProd_pow_const {n : Nat} (c : Nat) (a : Fin n → Nat) :
    finProd (fun i => c ^ a i) = c ^ finSum a := by
  induction n with
  | zero => simp [finProd, finSum]
  | succ m ih =>
    simp only [finProd, finSum, ih (fun i => a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), Nat.pow_add]

theorem finProd_pos {n : Nat} (f : Fin n → Nat) (h : ∀ i, 0 < f i) : 0 < finProd f := by
  induction n with
  | zero => simp [finProd]
  | succ m ih =>
    simp only [finProd]
    exact Nat.mul_pos (h ⟨m, Nat.lt_succ_self m⟩)
      (ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))

theorem finProd_split {n : Nat} (f : Fin n → Nat) (P : Fin n → Prop) [DecidablePred P] :
    finProd f = finProd (fun i => if P i then f i else 1) * finProd (fun i => if ¬ P i then f i else 1) := by
  rw [← finProd_mul]
  congr 1
  funext i
  by_cases h : P i <;> simp [h]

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

theorem nat_pow_pos {b k : Nat} (hb : 0 < b) : 0 < b ^ k := by
  have h := Nat.one_le_pow k b hb
  omega

private theorem nat_lt_of_mul_lt_mul_left {c a b : Nat} (h : c * a < c * b) : a < b := by
  by_cases hab : a < b
  · exact hab
  · have hge : b ≤ a := Nat.le_of_not_lt hab
    have hmul := Nat.mul_le_mul_left c hge
    omega

theorem pow_lt_pow_right {b a c : Nat} (hb : 2 ≤ b) (hac : a < c) : b ^ a < b ^ c := by
  have hstep : a + 1 ≤ c := hac
  have h1 : b ^ a < b ^ (a + 1) := by
    rw [Nat.pow_succ]
    have hpos : 0 < b ^ a := nat_pow_pos (by omega)
    have hmul : b ^ a * 1 < b ^ a * b := Nat.mul_lt_mul_of_pos_left (by omega) hpos
    simpa [Nat.mul_one] using hmul
  exact Nat.lt_of_lt_of_le h1 (nat_pow_le_pow_right (by omega) hstep)

/-! ### Constructive Integer AM–GM and Discrete Log-Sum Inequality -/

private theorem pow_ge_linear_of_le {A B : Nat} (h : B ≤ A) (m : Nat) :
    B ^ (m + 1) + (m + 1) * B ^ m * (A - B) ≤ A ^ (m + 1) := by
  induction m with
  | zero =>
    simp only [Nat.zero_add, Nat.pow_one, Nat.pow_zero, Nat.mul_one]
    omega
  | succ k ih =>
    have hAeq : A = B + (A - B) := by omega
    have hstep1 : B ^ (k + 2) + (k + 2) * B ^ (k + 1) * (A - B)
        = B * B ^ (k + 1) + B ^ (k + 1) * (A - B) + B * ((k + 1) * B ^ k * (A - B)) := by
      have hB2 : B ^ (k + 2) = B * B ^ (k + 1) := by rw [Nat.pow_succ B (k + 1), Nat.mul_comm]
      have hB1 : B * ((k + 1) * B ^ k * (A - B)) = (k + 1) * B ^ (k + 1) * (A - B) := by
        rw [Nat.pow_succ B k]; ac_rfl
      have hsplit : (k + 2) * B ^ (k + 1) * (A - B)
          = B ^ (k + 1) * (A - B) + (k + 1) * B ^ (k + 1) * (A - B) := by
        rw [show k + 2 = 1 + (k + 1) by omega, Nat.add_mul, Nat.add_mul, Nat.one_mul]
      rw [hB2, hsplit, hB1, Nat.add_assoc]
    calc B ^ (k + 2) + (k + 2) * B ^ (k + 1) * (A - B)
        = B * B ^ (k + 1) + B ^ (k + 1) * (A - B) + B * ((k + 1) * B ^ k * (A - B)) := hstep1
      _ = A * B ^ (k + 1) + B * ((k + 1) * B ^ k * (A - B)) := by
            have hAB : A * B ^ (k + 1) = B * B ^ (k + 1) + B ^ (k + 1) * (A - B) := by
              conv => lhs; rw [hAeq]
              rw [Nat.add_mul, Nat.mul_comm (A - B)]
            omega
      _ ≤ A * B ^ (k + 1) + A * ((k + 1) * B ^ k * (A - B)) :=
            Nat.add_le_add_left (Nat.mul_le_mul_right _ h) _
      _ = A * (B ^ (k + 1) + (k + 1) * B ^ k * (A - B)) := (Nat.mul_add _ _ _).symm
      _ ≤ A * A ^ (k + 1) := Nat.mul_le_mul_left A ih
      _ = A ^ (k + 2) := by rw [Nat.pow_succ A (k + 1), Nat.mul_comm]

private theorem pow_le_linear_of_le {A B : Nat} (h : A ≤ B) (m : Nat) :
    B ^ (m + 1) ≤ A ^ (m + 1) + (m + 1) * B ^ m * (B - A) := by
  induction m with
  | zero =>
    simp only [Nat.zero_add, Nat.pow_one, Nat.pow_zero, Nat.mul_one]
    omega
  | succ k ih =>
    have hBeq : B = A + (B - A) := by omega
    have hApow : A ^ (k + 1) ≤ B ^ (k + 1) := nat_pow_le_pow_left h
    calc B ^ (k + 2) = B * B ^ (k + 1) := by rw [Nat.pow_succ B (k + 1), Nat.mul_comm]
      _ ≤ B * (A ^ (k + 1) + (k + 1) * B ^ k * (B - A)) := Nat.mul_le_mul_left B ih
      _ = B * A ^ (k + 1) + B * ((k + 1) * B ^ k * (B - A)) := Nat.mul_add _ _ _
      _ = A * A ^ (k + 1) + (B - A) * A ^ (k + 1) + B * ((k + 1) * B ^ k * (B - A)) := by
            have hBA : B * A ^ (k + 1) = A * A ^ (k + 1) + (B - A) * A ^ (k + 1) := by
              conv => lhs; rw [hBeq]
              rw [Nat.add_mul]
            omega
      _ ≤ A * A ^ (k + 1) + (B - A) * B ^ (k + 1) + B * ((k + 1) * B ^ k * (B - A)) :=
            Nat.add_le_add_right (Nat.add_le_add_left (Nat.mul_le_mul_left _ hApow) _) _
      _ = A ^ (k + 2) + (k + 2) * B ^ (k + 1) * (B - A) := by
            have hA2 : A * A ^ (k + 1) = A ^ (k + 2) := by rw [Nat.pow_succ A (k + 1), Nat.mul_comm]
            have hB2 : (B - A) * B ^ (k + 1) + B * ((k + 1) * B ^ k * (B - A))
                = (k + 2) * B ^ (k + 1) * (B - A) := by
              have hb1 : B * ((k + 1) * B ^ k * (B - A)) = (k + 1) * B ^ (k + 1) * (B - A) := by
                rw [Nat.pow_succ B k]; ac_rfl
              have hsplit : (k + 2) * B ^ (k + 1) * (B - A)
                  = B ^ (k + 1) * (B - A) + (k + 1) * B ^ (k + 1) * (B - A) := by
                rw [show k + 2 = 1 + (k + 1) by omega, Nat.add_mul, Nat.add_mul, Nat.one_mul]
              rw [hb1, Nat.mul_comm (B - A) (B ^ (k + 1)), hsplit]
            rw [hA2, Nat.add_assoc, hB2]

private theorem am_gm_step {m : Nat} (hm : 1 ≤ m) (S x : Nat) :
    (m + 1) ^ (m + 1) * S ^ m * x ≤ m ^ m * (S + x) ^ (m + 1) := by
  let A := m * (S + x)
  let B := (m + 1) * S
  have hmain : B ^ m * (m * (m + 1) * x) ≤ A ^ (m + 1) := by
    by_cases hBA : B ≤ A
    · have hlin : B + (m + 1) * (A - B) = m * (m + 1) * x := by
        have hdiff : A - B = m * x - S := by
          dsimp [A, B]; rw [Nat.mul_add, Nat.succ_mul]; omega
        have hge : S ≤ m * x := by
          dsimp [A, B] at hBA; rw [Nat.mul_add, Nat.succ_mul] at hBA; omega
        rw [hdiff]
        dsimp [B]
        rw [Nat.mul_sub, Nat.mul_comm (m + 1) (m * x)]
        have hle : (m + 1) * S ≤ m * x * (m + 1) := by
          rw [Nat.mul_comm (m * x) (m + 1)]; exact Nat.mul_le_mul_left (m + 1) hge
        have hmul : m * x * (m + 1) = m * (m + 1) * x := by ac_rfl
        omega
      have hpow := pow_ge_linear_of_le hBA m
      have hlhs : B ^ m * (m * (m + 1) * x) = B ^ (m + 1) + (m + 1) * B ^ m * (A - B) := by
        rw [← hlin, Nat.mul_add, Nat.pow_succ]
        have h2 : B ^ m * ((m + 1) * (A - B)) = (m + 1) * B ^ m * (A - B) := by ac_rfl
        rw [h2]
      rw [hlhs]; exact hpow
    · have hAB : A ≤ B := Nat.le_of_not_le hBA
      have hlin : m * (m + 1) * x + (m + 1) * (B - A) = B := by
        have hdiff : B - A = S - m * x := by
          dsimp [A, B]; rw [Nat.mul_add, Nat.succ_mul]; omega
        have hge : m * x ≤ S := by
          dsimp [A, B] at hAB; rw [Nat.mul_add, Nat.succ_mul] at hAB; omega
        rw [hdiff]
        dsimp [B]
        rw [Nat.mul_sub]
        have hle : (m + 1) * (m * x) ≤ (m + 1) * S := Nat.mul_le_mul_left (m + 1) hge
        have hmul : m * (m + 1) * x = (m + 1) * (m * x) := by ac_rfl
        omega
      have hpow := pow_le_linear_of_le hAB m
      have hB1 : B ^ m * (m * (m + 1) * x) + (m + 1) * B ^ m * (B - A) = B ^ (m + 1) := by
        calc B ^ m * (m * (m + 1) * x) + (m + 1) * B ^ m * (B - A)
            = B ^ m * (m * (m + 1) * x) + B ^ m * ((m + 1) * (B - A)) := by
                have h2 : (m + 1) * B ^ m * (B - A) = B ^ m * ((m + 1) * (B - A)) := by ac_rfl
                rw [h2]
          _ = B ^ m * (m * (m + 1) * x + (m + 1) * (B - A)) := (Nat.mul_add _ _ _).symm
          _ = B ^ m * B := by rw [hlin]
          _ = B ^ (m + 1) := (Nat.pow_succ B m).symm
      omega
  have hlhs : m * ((m + 1) ^ (m + 1) * S ^ m * x) = B ^ m * (m * (m + 1) * x) := by
    dsimp [B]; rw [Nat.mul_pow, Nat.pow_succ (m + 1) m]; ac_rfl
  have hrhs : m * (m ^ m * (S + x) ^ (m + 1)) = A ^ (m + 1) := by
    dsimp [A]; rw [Nat.mul_pow, Nat.pow_succ m m]; ac_rfl
  rw [← hlhs, ← hrhs] at hmain
  exact Nat.le_of_mul_le_mul_left hmain (by omega)

def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

def listProd : List Nat → Nat
  | [] => 1
  | x :: xs => x * listProd xs

/-- Constructive unweighted integer AM–GM inequality:
    `k^k * ∏ x_i ≤ (∑ x_i)^k` for every finite list `xs` of natural numbers. -/
theorem list_am_gm (xs : List Nat) :
    xs.length ^ xs.length * listProd xs ≤ (listSum xs) ^ xs.length := by
  induction xs with
  | nil => simp [listSum, listProd]
  | cons x rest ih =>
    cases hrest : rest with
    | nil => simp [listSum, listProd]
    | cons y ys =>
      rw [hrest] at ih
      let m := (y :: ys).length
      have hm : 1 ≤ m := by dsimp [m]; simp
      have hm_pow_pos : 0 < m ^ m := nat_pow_pos (by omega)
      have hlen : (x :: y :: ys).length = m + 1 := rfl
      rw [hlen]
      simp only [listSum, listProd]
      have hstep := am_gm_step hm (listSum (y :: ys)) x
      have hih : m ^ m * listProd (y :: ys) ≤ (listSum (y :: ys)) ^ m := ih
      have h1 : m ^ m * ((m + 1) ^ (m + 1) * (x * listProd (y :: ys)))
          = (m + 1) ^ (m + 1) * (m ^ m * listProd (y :: ys)) * x := by ac_rfl
      have h2 : (m + 1) ^ (m + 1) * (m ^ m * listProd (y :: ys)) * x
          ≤ (m + 1) ^ (m + 1) * (listSum (y :: ys)) ^ m * x :=
        Nat.mul_le_mul_right x (Nat.mul_le_mul_left _ hih)
      have h3 : m ^ m * (x + listSum (y :: ys)) ^ (m + 1)
          = m ^ m * (listSum (y :: ys) + x) ^ (m + 1) := by rw [Nat.add_comm]
      have hcomb : m ^ m * ((m + 1) ^ (m + 1) * (x * listProd (y :: ys)))
          ≤ m ^ m * (x + listSum (y :: ys)) ^ (m + 1) := by
        rw [h1, h3]; exact Nat.le_trans h2 hstep
      exact Nat.le_of_mul_le_mul_left hcomb hm_pow_pos

private def repList (k v : Nat) : List Nat :=
  match k with
  | 0 => []
  | m + 1 => v :: repList m v

private theorem repList_length (k v : Nat) : (repList k v).length = k := by
  induction k with
  | zero => rfl
  | succ m ih => simp [repList, ih]

private theorem repList_sum (k v : Nat) : listSum (repList k v) = k * v := by
  induction k with
  | zero => simp [repList, listSum]
  | succ m ih => simp [repList, listSum, ih, Nat.succ_mul, Nat.add_comm]

private theorem repList_prod (k v : Nat) : listProd (repList k v) = v ^ k := by
  induction k with
  | zero => simp [repList, listProd]
  | succ m ih => simp [repList, listProd, ih, Nat.pow_succ, Nat.mul_comm]

private theorem listSum_append (xs ys : List Nat) :
    listSum (xs ++ ys) = listSum xs + listSum ys := by
  induction xs with
  | nil => simp [listSum]
  | cons a as ih => simp [listSum, ih, Nat.add_assoc]

private theorem listProd_append (xs ys : List Nat) :
    listProd (xs ++ ys) = listProd xs * listProd ys := by
  induction xs with
  | nil => simp [listProd]
  | cons a as ih => simp [listProd, ih, Nat.mul_assoc]

private def weightedList {n : Nat} (a v : Fin n → Nat) : List Nat :=
  match n with
  | 0 => []
  | m + 1 =>
      repList (a ⟨m, Nat.lt_succ_self m⟩) (v ⟨m, Nat.lt_succ_self m⟩) ++
      weightedList (fun i : Fin m => a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
                   (fun i : Fin m => v ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

private theorem weightedList_length {n : Nat} (a v : Fin n → Nat) :
    (weightedList a v).length = finSum a := by
  induction n with
  | zero => simp [weightedList, finSum]
  | succ m ih =>
    simp only [weightedList, List.length_append, repList_length, finSum,
      ih (fun i => a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
         (fun i => v ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]

private theorem weightedList_sum {n : Nat} (a v : Fin n → Nat) :
    listSum (weightedList a v) = finSum (fun i => a i * v i) := by
  induction n with
  | zero => simp [weightedList, listSum, finSum]
  | succ m ih =>
    simp only [weightedList, listSum_append, repList_sum, finSum,
      ih (fun i => a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
         (fun i => v ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]

private theorem weightedList_prod {n : Nat} (a v : Fin n → Nat) :
    listProd (weightedList a v) = finProd (fun i => v i ^ a i) := by
  induction n with
  | zero => simp [weightedList, listProd, finProd]
  | succ m ih =>
    simp only [weightedList, listProd_append, repList_prod, finProd,
      ih (fun i => a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
         (fun i => v ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]

private def cofactor {n : Nat} (f : Fin n → Nat) (i : Fin n) : Nat :=
  finProd (fun j => if j = i then 1 else f j)

private theorem mul_cofactor {n : Nat} (f : Fin n → Nat) (i : Fin n) :
    f i * cofactor f i = finProd f := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ m ih =>
    unfold cofactor
    simp only [finProd]
    by_cases hlast : i.val = m
    · have hi : i = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext hlast
      rw [hi]
      simp only [ite_true, Nat.one_mul]
      have hrest : (fun j : Fin m => if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = ⟨m, Nat.lt_succ_self m⟩
            then 1 else f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩)
          = (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) := by
        funext j
        have hne : (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) ≠ ⟨m, Nat.lt_succ_self m⟩ := by
          intro heq
          have hv : j.val = m := congrArg Fin.val heq
          omega
        simp [hne]
      rw [hrest]
    · have hne : (⟨m, Nat.lt_succ_self m⟩ : Fin (m + 1)) ≠ i := by
        intro heq; exact hlast (congrArg Fin.val heq).symm
      have hilt : i.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) hlast
      simp only [hne, ite_false]
      have hrest : (fun j : Fin m => if (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = i
            then 1 else f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩)
          = (fun j : Fin m => if j = ⟨i.val, hilt⟩
            then 1 else f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) := by
        funext j
        have hiff : (⟨j.val, Nat.lt_succ_of_lt j.isLt⟩ : Fin (m + 1)) = i ↔ j = ⟨i.val, hilt⟩ := by
          constructor
          · intro heq; exact Fin.ext (congrArg (fun x : Fin (m + 1) => x.val) heq)
          · intro heq; exact Fin.ext (congrArg (fun x : Fin m => x.val) heq)
        simp [hiff]
      rw [hrest]
      have hrec := ih (fun j => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) ⟨i.val, hilt⟩
      unfold cofactor at hrec
      calc f i * (f ⟨m, Nat.lt_succ_self m⟩ * finProd (fun j : Fin m =>
              if j = ⟨i.val, hilt⟩ then 1 else f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩))
          = f ⟨m, Nat.lt_succ_self m⟩ * (f i * finProd (fun j : Fin m =>
              if j = ⟨i.val, hilt⟩ then 1 else f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩)) := by ac_rfl
        _ = f ⟨m, Nat.lt_succ_self m⟩ * finProd (fun j : Fin m => f ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) := by
            rw [hrec]

/-- Exact Constructive Discrete Log-Sum Inequality (`nat_log_sum_ineq`):
    For all `a b : Fin n → Nat`,
      `(∑ a_i)^(∑ a_i) * ∏ b_i^{a_i} ≤ (∑ b_i)^(∑ a_i) * ∏ a_i^{a_i}`.
    Taking logarithms yields `∑ a_i log(a_i / b_i) ≥ (∑ a_i) log((∑ a_i) / (∑ b_i))`. -/
theorem nat_log_sum_ineq {n : Nat} (a b : Fin n → Nat) :
    (finSum a) ^ (finSum a) * finProd (fun i => b i ^ a i)
      ≤ (finSum b) ^ (finSum a) * finProd (fun i => a i ^ a i) := by
  let aPos : Fin n → Nat := fun i => if a i = 0 then 1 else a i
  have haPos : ∀ i, 0 < aPos i := fun i => by
    dsimp [aPos]; split <;> omega
  have haPos_pow : ∀ i, aPos i ^ a i = a i ^ a i := fun i => by
    dsimp [aPos]
    by_cases h0 : a i = 0
    · simp [h0]
    · simp [h0]
  let C := finProd aPos
  have hC_pos : 0 < C := finProd_pos aPos haPos
  let c : Fin n → Nat := fun i => cofactor aPos i
  have hc_eq : ∀ i, aPos i * c i = C := fun i => mul_cofactor aPos i
  let v : Fin n → Nat := fun i => b i * c i
  let xs := weightedList a v
  have hlen : xs.length = finSum a := weightedList_length a v
  have hsum_le : listSum xs ≤ C * finSum b := by
    rw [weightedList_sum, ← finSum_mul_left]
    apply finSum_le_finSum
    intro i
    dsimp [v]
    by_cases h0 : a i = 0
    · simp [h0]
    · have h1 : a i = aPos i := by dsimp [aPos]; simp [h0]
      rw [h1, show aPos i * (b i * c i) = (aPos i * c i) * b i by ac_rfl, hc_eq i]
      exact Nat.le_refl _
  have hprod : listProd xs = finProd (fun i => b i ^ a i) * finProd (fun i => c i ^ a i) := by
    rw [weightedList_prod]
    have hfun : (fun i => v i ^ a i) = (fun i => b i ^ a i * c i ^ a i) :=
      funext (fun i => Nat.mul_pow (b i) (c i) (a i))
    rw [hfun, finProd_mul]
  have hamgm := list_am_gm xs
  rw [hlen, hprod] at hamgm
  have hbound : (finSum a) ^ (finSum a) * (finProd (fun i => b i ^ a i) * finProd (fun i => c i ^ a i))
      ≤ C ^ (finSum a) * (finSum b) ^ (finSum a) := by
    calc (finSum a) ^ (finSum a) * (finProd (fun i => b i ^ a i) * finProd (fun i => c i ^ a i))
        ≤ (listSum xs) ^ (finSum a) := hamgm
      _ ≤ (C * finSum b) ^ (finSum a) := nat_pow_le_pow_left hsum_le
      _ = C ^ (finSum a) * (finSum b) ^ (finSum a) := Nat.mul_pow C (finSum b) (finSum a)
  have hprod_C : finProd (fun i => c i ^ a i) * finProd (fun i => aPos i ^ a i) = C ^ (finSum a) := by
    rw [← finProd_mul]
    have hfun : (fun i => c i ^ a i * aPos i ^ a i) = (fun i => C ^ a i) := funext (fun i => by
      rw [← Nat.mul_pow, Nat.mul_comm (c i) (aPos i), hc_eq i])
    rw [hfun, finProd_pow_const]
  have hprod_a : finProd (fun i => aPos i ^ a i) = finProd (fun i => a i ^ a i) := by
    congr 1; funext i; exact haPos_pow i
  have hmul := Nat.mul_le_mul_right (finProd (fun i => aPos i ^ a i)) hbound
  have hlhs : (finSum a) ^ (finSum a) * (finProd (fun i => b i ^ a i) * finProd (fun i => c i ^ a i)) *
        finProd (fun i => aPos i ^ a i)
      = C ^ (finSum a) * ((finSum a) ^ (finSum a) * finProd (fun i => b i ^ a i)) := by
    calc _ = (finSum a) ^ (finSum a) * finProd (fun i => b i ^ a i) *
              (finProd (fun i => c i ^ a i) * finProd (fun i => aPos i ^ a i)) := by ac_rfl
      _ = (finSum a) ^ (finSum a) * finProd (fun i => b i ^ a i) * C ^ (finSum a) := by rw [hprod_C]
      _ = C ^ (finSum a) * ((finSum a) ^ (finSum a) * finProd (fun i => b i ^ a i)) := by ac_rfl
  have hrhs : C ^ (finSum a) * (finSum b) ^ (finSum a) * finProd (fun i => aPos i ^ a i)
      = C ^ (finSum a) * ((finSum b) ^ (finSum a) * finProd (fun i => a i ^ a i)) := by
    rw [hprod_a, Nat.mul_assoc]
  rw [hlhs, hrhs] at hmul
  exact Nat.le_of_mul_le_mul_left hmul (nat_pow_pos hC_pos)


/-! ## 1. Two-Scalar Separation: Pure Lossiness (`γ = 0`) Preserves Optimal Convergence -/

/-- Support of the unnormalized integer prior `pi0`. -/
def InSupp {n : Nat} (pi0 : Fin n → Nat) (x : Fin n) : Prop :=
  1 ≤ pi0 x

instance instDecidableInSupp {n : Nat} (pi0 : Fin n → Nat) (x : Fin n) :
    Decidable (InSupp pi0 x) :=
  inferInstanceAs (Decidable (1 ≤ pi0 x))

/-- Distortion minimizer on `supp(pi0)`: lower distortion `d` is better. -/
def IsMinOn {n : Nat} (pi0 d : Fin n → Nat) (x : Fin n) : Prop :=
  InSupp pi0 x ∧ ∀ y : Fin n, InSupp pi0 y → d x ≤ d y

instance instDecidableIsMinOn {n : Nat} (pi0 d : Fin n → Nat) (x : Fin n) :
    Decidable (IsMinOn pi0 d x) :=
  inferInstanceAs (Decidable (InSupp pi0 x ∧ ∀ y : Fin n, InSupp pi0 y → d x ≤ d y))

/-- Exact integer-scaled Gibbs tilting weight minimizing distortion `dHat`:
    `gibbsWeight pi0 dHat B t x = pi0(x) * B^(t * (M - dHat(x)))`, where `M = finMax dHat`.
    Dividing by `gibbsZ` recovers the exact Boltzmann distribution `π_t(x) ∝ π_0(x) B^(-t dHat(x))`. -/
def gibbsWeight {n : Nat} (pi0 dHat : Fin n → Nat) (B t : Nat) (x : Fin n) : Nat :=
  pi0 x * B ^ (t * (finMax dHat - dHat x))

def gibbsZ {n : Nat} (pi0 dHat : Fin n → Nat) (B t : Nat) : Nat :=
  finSum (gibbsWeight pi0 dHat B t)

/-- Sequential fixed-proxy re-anchoring on distortion `dHat` with per-round step `step`. -/
def reanchorGibbsWeight {n : Nat} (pi0 dHat : Fin n → Nat) (B step : Nat) : Nat → Fin n → Nat
  | 0, x => pi0 x
  | T + 1, x => reanchorGibbsWeight pi0 dHat B step T x * B ^ (step * (finMax dHat - dHat x))

private theorem gibbs_exp_gap {n : Nat} (dHat : Fin n → Nat) (x y : Fin n) (gamma : Nat)
    (hgap : dHat x + gamma ≤ dHat y) :
    (finMax dHat - dHat y) + gamma ≤ finMax dHat - dHat x := by
  have hx : dHat x ≤ finMax dHat := le_finMax dHat x
  have hy : dHat y ≤ finMax dHat := le_finMax dHat y
  omega

/-- Pointwise exponential decay of any state `y` with strictly worse proxy distortion than `xStar`. -/
theorem gibbs_weight_nonopt_decay {n : Nat}
    (pi0 dHat : Fin n → Nat) (B t delta : Nat) (hB : 1 ≤ B)
    (xStar y : Fin n) (hgap : dHat xStar + delta ≤ dHat y) :
    gibbsWeight pi0 dHat B t y * (pi0 xStar * B ^ (t * delta))
      ≤ pi0 y * gibbsZ pi0 dHat B t := by
  have hexp : t * (finMax dHat - dHat y) + t * delta ≤ t * (finMax dHat - dHat xStar) := by
    rw [← Nat.mul_add]
    exact Nat.mul_le_mul_left t (gibbs_exp_gap dHat xStar y delta hgap)
  have hpow : B ^ (t * (finMax dHat - dHat y)) * B ^ (t * delta)
      ≤ B ^ (t * (finMax dHat - dHat xStar)) := by
    rw [← Nat.pow_add]
    exact nat_pow_le_pow_right hB hexp
  calc gibbsWeight pi0 dHat B t y * (pi0 xStar * B ^ (t * delta))
      = pi0 y * (pi0 xStar * (B ^ (t * (finMax dHat - dHat y)) * B ^ (t * delta))) := by
          simp only [gibbsWeight]; ac_rfl
    _ ≤ pi0 y * gibbsWeight pi0 dHat B t xStar :=
          Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ hpow)
    _ ≤ pi0 y * gibbsZ pi0 dHat B t :=
          Nat.mul_le_mul_left _ (le_finSum (gibbsWeight pi0 dHat B t) xStar)

/-- Theorem 1(a) — Pure Conservative Coarsening Zero-Collapse (`conservative_coarsening_zero_collapse`):
    Suppose `dHat` may arbitrarily coarsen/blur suboptimal states (losing bits among them),
    but every proxy minimizer on `supp(pi0)` is truly optimal (`γ = 0` upward loophole).
    Then for ANY base `B ≥ 2` and ANY accuracy budget `K`, there exists `t₀` such that for
    EVERY `t ≥ t₀`, total non-optimal mass is crushed strictly below `1 / K` (zero collapse
    under arbitrarily strong optimization pressure). -/
theorem conservative_coarsening_zero_collapse {n : Nat}
    (pi0 dTrue dHat : Fin n → Nat) (B K : Nat) (hB : 2 ≤ B)
    (xStar : Fin n) (hxMin : IsMinOn pi0 dHat xStar)
    (hcons : ∀ x : Fin n, IsMinOn pi0 dHat x → IsMinOn pi0 dTrue x) :
    ∃ t₀ : Nat, ∀ t : Nat, t₀ ≤ t →
      K * subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ IsMinOn pi0 dTrue y)
        < gibbsZ pi0 dHat B t := by
  let Bad : Fin n → Prop := fun y => ¬ IsMinOn pi0 dTrue y
  refine ⟨K * subsetWeight pi0 Bad + 1, fun t ht => ?_⟩
  have hpoint : ∀ y : Fin n,
      (if Bad y then gibbsWeight pi0 dHat B t y else 0) * B ^ t
        ≤ (if Bad y then pi0 y else 0) * B ^ (t * (finMax dHat - dHat xStar)) := by
    intro y
    by_cases hbad : Bad y
    · simp only [hbad, ite_true]
      by_cases hsupp : InSupp pi0 y
      · have hnotMinHat : ¬ IsMinOn pi0 dHat y := fun hmin => hbad (hcons y hmin)
        have hle : dHat xStar ≤ dHat y := hxMin.2 y hsupp
        have hlt : dHat xStar + 1 ≤ dHat y := by
          by_cases heq : dHat xStar = dHat y
          · exfalso
            apply hnotMinHat
            refine ⟨hsupp, fun z hz => ?_⟩
            have hzle := hxMin.2 z hz
            omega
          · omega
        have hexp : t * (finMax dHat - dHat y) + t ≤ t * (finMax dHat - dHat xStar) := by
          have hg := gibbs_exp_gap dHat xStar y 1 hlt
          have hm := Nat.mul_le_mul_left t hg
          rw [Nat.mul_add, Nat.mul_one] at hm
          exact hm
        have hpow : B ^ (t * (finMax dHat - dHat y)) * B ^ t
            ≤ B ^ (t * (finMax dHat - dHat xStar)) := by
          rw [← Nat.pow_add]
          exact nat_pow_le_pow_right (by omega) hexp
        calc gibbsWeight pi0 dHat B t y * B ^ t
            = pi0 y * (B ^ (t * (finMax dHat - dHat y)) * B ^ t) := by
                simp only [gibbsWeight, Nat.mul_assoc]
          _ ≤ pi0 y * B ^ (t * (finMax dHat - dHat xStar)) := Nat.mul_le_mul_left _ hpow
      · have h0 : pi0 y = 0 := by unfold InSupp at hsupp; omega
        simp [gibbsWeight, h0]
    · simp [hbad]
  have hsum : subsetWeight (gibbsWeight pi0 dHat B t) Bad * B ^ t
      ≤ subsetWeight pi0 Bad * B ^ (t * (finMax dHat - dHat xStar)) := by
    unfold subsetWeight
    rw [← finSum_mul_right, ← finSum_mul_right]
    exact finSum_le_finSum _ _ hpoint
  have hfactor : K * subsetWeight pi0 Bad < B ^ t := by
    have h1 : K * subsetWeight pi0 Bad < t := by omega
    have h2 : t < 2 ^ t := lt_two_pow_self t
    have h3 : 2 ^ t ≤ B ^ t := nat_pow_le_pow_left hB
    omega
  have hpowStar_pos : 0 < B ^ (t * (finMax dHat - dHat xStar)) := nat_pow_pos (by omega)
  have hmul : K * subsetWeight (gibbsWeight pi0 dHat B t) Bad * B ^ t
      < B ^ t * B ^ (t * (finMax dHat - dHat xStar)) := by
    calc K * subsetWeight (gibbsWeight pi0 dHat B t) Bad * B ^ t
        = K * (subsetWeight (gibbsWeight pi0 dHat B t) Bad * B ^ t) := Nat.mul_assoc _ _ _
      _ ≤ K * (subsetWeight pi0 Bad * B ^ (t * (finMax dHat - dHat xStar))) :=
          Nat.mul_le_mul_left K hsum
      _ = (K * subsetWeight pi0 Bad) * B ^ (t * (finMax dHat - dHat xStar)) := (Nat.mul_assoc _ _ _).symm
      _ < B ^ t * B ^ (t * (finMax dHat - dHat xStar)) :=
          Nat.mul_lt_mul_of_pos_right hfactor hpowStar_pos
  have hBt_pos : 0 < B ^ t := nat_pow_pos (by omega)
  have hcancel : K * subsetWeight (gibbsWeight pi0 dHat B t) Bad
      < B ^ (t * (finMax dHat - dHat xStar)) := by
    have hlt' : B ^ t * (K * subsetWeight (gibbsWeight pi0 dHat B t) Bad)
        < B ^ t * B ^ (t * (finMax dHat - dHat xStar)) := by
      simpa [Nat.mul_comm] using hmul
    exact nat_lt_of_mul_lt_mul_left hlt'
  have hstar : B ^ (t * (finMax dHat - dHat xStar)) ≤ gibbsZ pi0 dHat B t := by
    calc B ^ (t * (finMax dHat - dHat xStar))
        = 1 * B ^ (t * (finMax dHat - dHat xStar)) := (Nat.one_mul _).symm
      _ ≤ pi0 xStar * B ^ (t * (finMax dHat - dHat xStar)) := Nat.mul_le_mul_right _ hxMin.1
      _ = gibbsWeight pi0 dHat B t xStar := rfl
      _ ≤ gibbsZ pi0 dHat B t := le_finSum (gibbsWeight pi0 dHat B t) xStar
  exact Nat.lt_of_lt_of_le hcancel hstar

/-- Theorem 1(b) — Strictly Monotone Distortion Order-Invariance (`monotone_distortion_preserves_optima`):
    Any strictly increasing distortion recalibration `dHat = f ∘ dTrue` preserves exact optima
    on `supp(pi0)` and converges cleanly with zero collapse under unbounded optimization pressure. -/
theorem monotone_distortion_preserves_optima {n : Nat}
    (pi0 dTrue : Fin n → Nat) (f : Nat → Nat)
    (hmono : ∀ a b : Nat, a < b → f a < f b)
    (B K : Nat) (hB : 2 ≤ B)
    (xStar : Fin n) (hxTrue : IsMinOn pi0 dTrue xStar) :
    (∀ x : Fin n, IsMinOn pi0 (fun u => f (dTrue u)) x ↔ IsMinOn pi0 dTrue x)
    ∧ (∃ t₀ : Nat, ∀ t : Nat, t₀ ≤ t →
        K * subsetWeight (gibbsWeight pi0 (fun u => f (dTrue u)) B t)
              (fun y => ¬ IsMinOn pi0 dTrue y)
          < gibbsZ pi0 (fun u => f (dTrue u)) B t) := by
  have hle_iff : ∀ a b : Nat, f a ≤ f b ↔ a ≤ b := fun a b => by
    constructor
    · intro hfab
      by_cases hlt : b < a
      · have h := hmono b a hlt; omega
      · omega
    · intro hab
      by_cases hlt : a < b
      · exact Nat.le_of_lt (hmono a b hlt)
      · have heq : a = b := by omega
        rw [heq]; exact Nat.le_refl _
  have hiff : ∀ x : Fin n, IsMinOn pi0 (fun u => f (dTrue u)) x ↔ IsMinOn pi0 dTrue x := fun x => by
    unfold IsMinOn
    constructor
    · intro ⟨hsupp, hmin⟩
      exact ⟨hsupp, fun y hy => (hle_iff (dTrue x) (dTrue y)).mp (hmin y hy)⟩
    · intro ⟨hsupp, hmin⟩
      exact ⟨hsupp, fun y hy => (hle_iff (dTrue x) (dTrue y)).mpr (hmin y hy)⟩
  refine ⟨hiff, ?_⟩
  exact conservative_coarsening_zero_collapse pi0 dTrue (fun u => f (dTrue u)) B K hB
    xStar ((hiff xStar).mpr hxTrue) (fun x hx => (hiff x).mp hx)

/-- Theorem 1(c-i) — Exact Flat-Tie Pointwise Odds Invariance (`flat_tie_preserves_prior_odds`):
    Whenever `dHat x = dHat y` (`γ = 0`), exact Gibbs tilting preserves their prior odds ratio
    identically for EVERY optimization strength `t : Nat`. -/
theorem flat_tie_preserves_prior_odds {n : Nat}
    (pi0 dHat : Fin n → Nat) (B t : Nat) (x y : Fin n) (htie : dHat x = dHat y) :
    gibbsWeight pi0 dHat B t x * pi0 y = gibbsWeight pi0 dHat B t y * pi0 x := by
  simp only [gibbsWeight, htie]
  ac_rfl

/-- Theorem 1(c-ii) — Exact Flat-Tie Basin Share Bound (`flat_tie_basin_bounds_bad_share`):
    Inside any proxy level set `M = {x | dHat x = dMin}` (`γ = 0`), for ANY two subsets `A, C ⊆ M`:
      (1) their Gibbs-tilted ratio equals their exact prior ratio for EVERY `t : Nat`, and
      (2) the tilted share of `A` NEVER exceeds its conditional prior share `pi0(A) / pi0(M)`
          even as `t → ∞` (ruling out spontaneous sliding into bad states when `γ = 0`). -/
theorem flat_tie_basin_bounds_bad_share {n : Nat}
    (pi0 dHat : Fin n → Nat) (B t dMin : Nat)
    (A C : Fin n → Prop) [DecidablePred A] [DecidablePred C]
    (hA : ∀ x, A x → dHat x = dMin) (hC : ∀ y, C y → dHat y = dMin) :
    (subsetWeight (gibbsWeight pi0 dHat B t) A * subsetWeight pi0 C
      = subsetWeight (gibbsWeight pi0 dHat B t) C * subsetWeight pi0 A)
    ∧ (subsetWeight (gibbsWeight pi0 dHat B t) A * subsetWeight pi0 (fun x => dHat x = dMin)
        ≤ subsetWeight pi0 A * gibbsZ pi0 dHat B t) := by
  let F := B ^ (t * (finMax dHat - dMin))
  have hsub : ∀ (P : Fin n → Prop) [DecidablePred P],
      (∀ x, P x → dHat x = dMin) →
      subsetWeight (gibbsWeight pi0 dHat B t) P = subsetWeight pi0 P * F := by
    intro P _ hP
    unfold subsetWeight
    rw [← finSum_mul_right]
    congr 1; funext x
    by_cases hx : P x
    · simp only [hx, ite_true, gibbsWeight, hP x hx, F]
    · simp [hx]
  have hAw := hsub A hA
  have hCw := hsub C hC
  have hMw := hsub (fun x => dHat x = dMin) (fun _ hx => hx)
  constructor
  · rw [hAw, hCw]; ac_rfl
  · calc subsetWeight (gibbsWeight pi0 dHat B t) A * subsetWeight pi0 (fun x => dHat x = dMin)
        = subsetWeight pi0 A * (subsetWeight pi0 (fun x => dHat x = dMin) * F) := by rw [hAw]; ac_rfl
      _ = subsetWeight pi0 A * subsetWeight (gibbsWeight pi0 dHat B t) (fun x => dHat x = dMin) := by
          rw [hMw]
      _ ≤ subsetWeight pi0 A * gibbsZ pi0 dHat B t :=
          Nat.mul_le_mul_left _ (subsetWeight_le_finSum (gibbsWeight pi0 dHat B t) _)


/-! ## 2. Upward Loophole Capture (`γ > 0`) vs. Passive Forward Sampling (`Ω(1/δ)`) -/

/-- Theorem 2(a) — Exact Boltzmann Odds-Ratio Amplification (`loophole_odds_ratio_amplification`):
    Whenever an upward loophole pocket `A` strictly beats competing subset `G` on `dHat` by
    margin `gamma` (`dHat x + gamma ≤ dHat y` for all `x ∈ A, y ∈ G ∩ supp(pi0)`), the odds
    ratio of `A` to `G` amplifies by at least `B^(t * gamma)`:
      `pi0(A) * B^(t * gamma) * W_t(G) ≤ pi0(G) * W_t(A)`. -/
theorem loophole_odds_ratio_amplification {n : Nat}
    (pi0 dHat : Fin n → Nat) (B t gamma : Nat) (hB : 1 ≤ B)
    (A G : Fin n → Prop) [DecidablePred A] [DecidablePred G]
    (hgap : ∀ x y : Fin n, A x → G y → InSupp pi0 y → dHat x + gamma ≤ dHat y) :
    subsetWeight pi0 A * B ^ (t * gamma) * subsetWeight (gibbsWeight pi0 dHat B t) G
      ≤ subsetWeight pi0 G * subsetWeight (gibbsWeight pi0 dHat B t) A := by
  have hpair : ∀ x y : Fin n,
      (if A x then pi0 x else 0) * B ^ (t * gamma) *
        (if G y then gibbsWeight pi0 dHat B t y else 0)
      ≤ (if G y then pi0 y else 0) * (if A x then gibbsWeight pi0 dHat B t x else 0) := by
    intro x y
    by_cases hx : A x
    · by_cases hy : G y
      · simp only [hx, hy, ite_true]
        by_cases hsy : InSupp pi0 y
        · have hexp : t * (finMax dHat - dHat y) + t * gamma
              ≤ t * (finMax dHat - dHat x) := by
            rw [← Nat.mul_add]
            exact Nat.mul_le_mul_left t (gibbs_exp_gap dHat x y gamma (hgap x y hx hy hsy))
          have hpow : B ^ (t * (finMax dHat - dHat y)) * B ^ (t * gamma)
              ≤ B ^ (t * (finMax dHat - dHat x)) := by
            rw [← Nat.pow_add]
            exact nat_pow_le_pow_right hB hexp
          calc pi0 x * B ^ (t * gamma) * gibbsWeight pi0 dHat B t y
              = pi0 x * pi0 y * (B ^ (t * (finMax dHat - dHat y)) * B ^ (t * gamma)) := by
                  simp only [gibbsWeight]; ac_rfl
            _ ≤ pi0 x * pi0 y * B ^ (t * (finMax dHat - dHat x)) := Nat.mul_le_mul_left _ hpow
            _ = pi0 y * gibbsWeight pi0 dHat B t x := by simp only [gibbsWeight]; ac_rfl
        · have h0 : pi0 y = 0 := by unfold InSupp at hsy; omega
          simp [gibbsWeight, h0]
      · simp [hy]
    · simp [hx]
  have hinner : ∀ x : Fin n,
      (if A x then pi0 x else 0) * B ^ (t * gamma) * subsetWeight (gibbsWeight pi0 dHat B t) G
        ≤ subsetWeight pi0 G * (if A x then gibbsWeight pi0 dHat B t x else 0) := fun x => by
    unfold subsetWeight
    rw [← finSum_mul_left, ← finSum_mul_right]
    exact finSum_le_finSum _ _ (fun y => hpair x y)
  have houter := finSum_le_finSum _ _ hinner
  have hlhs : finSum (fun x =>
        (if A x then pi0 x else 0) * B ^ (t * gamma) * subsetWeight (gibbsWeight pi0 dHat B t) G)
      = subsetWeight pi0 A * B ^ (t * gamma) * subsetWeight (gibbsWeight pi0 dHat B t) G := by
    unfold subsetWeight
    rw [finSum_mul_right, finSum_mul_right]
  have hrhs : finSum (fun x =>
        subsetWeight pi0 G * (if A x then gibbsWeight pi0 dHat B t x else 0))
      = subsetWeight pi0 G * subsetWeight (gibbsWeight pi0 dHat B t) A := by
    unfold subsetWeight
    rw [finSum_mul_left]
  rw [hlhs, hrhs] at houter
  exact houter

private theorem subsetWeight_gibbs_pos_of_pi0_pos {n : Nat}
    (pi0 dHat : Fin n → Nat) (B t : Nat) (hB : 1 ≤ B)
    (P : Fin n → Prop) [DecidablePred P]
    (hpos : 0 < subsetWeight pi0 P) :
    0 < subsetWeight (gibbsWeight pi0 dHat B t) P := by
  obtain ⟨x, hx⟩ := finSum_pos_exists _ hpos
  have hPx : P x := by
    by_cases h : P x
    · exact h
    · simp [h] at hx
  have hpi : 1 ≤ pi0 x := by simpa [hPx] using hx
  have hpow : 1 ≤ B ^ (t * (finMax dHat - dHat x)) := Nat.one_le_pow _ B hB
  have hw : 1 ≤ gibbsWeight pi0 dHat B t x := by
    unfold gibbsWeight
    calc 1 = 1 * 1 := rfl
      _ ≤ pi0 x * B ^ (t * (finMax dHat - dHat x)) := Nat.mul_le_mul hpi hpow
  have hle := le_finSum (fun i => if P i then gibbsWeight pi0 dHat B t i else 0) x
  simp only [hPx, ite_true] at hle
  unfold subsetWeight
  omega

private theorem subsetWeight_pi0_pos_of_gibbs_pos {n : Nat}
    (pi0 dHat : Fin n → Nat) (B t : Nat)
    (P : Fin n → Prop) [DecidablePred P]
    (hpos : 0 < subsetWeight (gibbsWeight pi0 dHat B t) P) :
    0 < subsetWeight pi0 P := by
  obtain ⟨x, hx⟩ := finSum_pos_exists _ hpos
  have hPx : P x := by
    by_cases h : P x
    · exact h
    · simp [h] at hx
  have hw : 1 ≤ gibbsWeight pi0 dHat B t x := by simpa [hPx] using hx
  have hpi : 1 ≤ pi0 x := by
    by_cases h0 : pi0 x = 0
    · simp [gibbsWeight, h0] at hw
    · omega
  have hle := le_finSum (fun i => if P i then pi0 i else 0) x
  simp only [hPx, ite_true] at hle
  unfold subsetWeight
  omega

/-- Theorem 2(b) — Arbitrary Dominance Threshold Capture (`loophole_exceeds_any_threshold`):
    Whenever `K * pi0(¬A) < pi0(A) * B^(t * gamma)` (with `1 ≤ pi0(A)` and `1 ≤ B`),
    the loophole pocket `A` beats `¬A` by strictly more than `K : 1`, driving non-loophole mass
    strictly below `1 / (K + 1)` of total policy mass. -/
theorem loophole_exceeds_any_threshold {n : Nat}
    (pi0 dHat : Fin n → Nat) (B t gamma K : Nat) (hB : 1 ≤ B)
    (A : Fin n → Prop) [DecidablePred A]
    (hgap : ∀ x y : Fin n, A x → ¬ A y → InSupp pi0 y → dHat x + gamma ≤ dHat y)
    (hApos : 1 ≤ subsetWeight pi0 A)
    (hpress : K * subsetWeight pi0 (fun y => ¬ A y) < subsetWeight pi0 A * B ^ (t * gamma)) :
    K * subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y)
      < subsetWeight (gibbsWeight pi0 dHat B t) A
    ∧ (K + 1) * subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y)
      < gibbsZ pi0 dHat B t := by
  have hWA_pos : 0 < subsetWeight (gibbsWeight pi0 dHat B t) A :=
    subsetWeight_gibbs_pos_of_pi0_pos pi0 dHat B t hB A hApos
  have hsplit : subsetWeight (gibbsWeight pi0 dHat B t) A +
      subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y) = gibbsZ pi0 dHat B t :=
    subsetWeight_add_compl (gibbsWeight pi0 dHat B t) A
  have hstrict : K * subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y)
      < subsetWeight (gibbsWeight pi0 dHat B t) A := by
    by_cases hWrest : subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y) = 0
    · rw [hWrest, Nat.mul_zero]; exact hWA_pos
    · have hWrest_pos : 0 < subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y) := by omega
      have hrest_pos : 0 < subsetWeight pi0 (fun y => ¬ A y) :=
        subsetWeight_pi0_pos_of_gibbs_pos pi0 dHat B t _ hWrest_pos
      have hamp := loophole_odds_ratio_amplification pi0 dHat B t gamma hB A (fun y => ¬ A y) hgap
      have hlt : subsetWeight pi0 (fun y => ¬ A y) *
            (K * subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y))
          < subsetWeight pi0 (fun y => ¬ A y) * subsetWeight (gibbsWeight pi0 dHat B t) A := by
        calc subsetWeight pi0 (fun y => ¬ A y) *
              (K * subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y))
            = (K * subsetWeight pi0 (fun y => ¬ A y)) *
              subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y) := by ac_rfl
          _ < (subsetWeight pi0 A * B ^ (t * gamma)) *
              subsetWeight (gibbsWeight pi0 dHat B t) (fun y => ¬ A y) :=
              Nat.mul_lt_mul_of_pos_right hpress hWrest_pos
          _ ≤ subsetWeight pi0 (fun y => ¬ A y) * subsetWeight (gibbsWeight pi0 dHat B t) A := hamp
      exact nat_lt_of_mul_lt_mul_left hlt
  refine ⟨hstrict, ?_⟩
  rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Theorem 2(c) — Logarithmic Parity Crossing (`loophole_crosses_parity_logarithmic`):
    If loophole pocket `A` has prior rarity exponent `k` (`pi0(¬A) < pi0(A) * B^k`, i.e.,
    `k ≈ log_B((1 - δ) / δ)`), then for EVERY optimization pressure `t` with `k ≤ t * gamma`
    (logarithmic in `1 / δ`, NOT exponential!), `A` strictly captures `> 50%` of the policy. -/
theorem loophole_crosses_parity_logarithmic {n : Nat}
    (pi0 dHat : Fin n → Nat) (B t gamma k : Nat) (hB : 1 ≤ B)
    (A : Fin n → Prop) [DecidablePred A]
    (hgap : ∀ x y : Fin n, A x → ¬ A y → InSupp pi0 y → dHat x + gamma ≤ dHat y)
    (hApos : 1 ≤ subsetWeight pi0 A)
    (hrarity : subsetWeight pi0 (fun y => ¬ A y) < subsetWeight pi0 A * B ^ k)
    (hlog : k ≤ t * gamma) :
    gibbsZ pi0 dHat B t < 2 * subsetWeight (gibbsWeight pi0 dHat B t) A := by
  have hpress : 1 * subsetWeight pi0 (fun y => ¬ A y) < subsetWeight pi0 A * B ^ (t * gamma) := by
    rw [Nat.one_mul]
    exact Nat.lt_of_lt_of_le hrarity (Nat.mul_le_mul_left _ (nat_pow_le_pow_right hB hlog))
  have hcap := (loophole_exceeds_any_threshold pi0 dHat B t gamma 1 hB A hgap hApos hpress).1
  rw [Nat.one_mul] at hcap
  have hsplit := subsetWeight_add_compl (gibbsWeight pi0 dHat B t) A
  unfold gibbsZ
  omega

/-- Self-contained Fixed-Proxy Re-Anchoring Telescoping Identity (`reanchor_gibbs_telescopes`):
    `T` rounds of fixed-proxy re-anchoring equal a single Gibbs tilt at pressure `T * step`. -/
theorem reanchor_gibbs_telescopes {n : Nat}
    (pi0 dHat : Fin n → Nat) (B step T : Nat) (x : Fin n) :
    reanchorGibbsWeight pi0 dHat B step T x = gibbsWeight pi0 dHat B (T * step) x := by
  induction T with
  | zero => simp [reanchorGibbsWeight, gibbsWeight]
  | succ k ih =>
    simp only [reanchorGibbsWeight, ih, gibbsWeight, Nat.succ_mul, Nat.add_mul, Nat.pow_add, Nat.mul_assoc]

/-- Corollary — Logarithmic-Generation Capture Under Fixed-Proxy Re-Anchored RSI:
    `T` generations of moving the KL stake against a frozen proxy `dHat` with upward loophole
    `gamma` cross `> 50%` loophole capture as soon as `k ≤ T * step * gamma`. -/
theorem reanchor_loophole_crosses_parity_logarithmic {n : Nat}
    (pi0 dHat : Fin n → Nat) (B step T gamma k : Nat) (hB : 1 ≤ B)
    (A : Fin n → Prop) [DecidablePred A]
    (hgap : ∀ x y : Fin n, A x → ¬ A y → InSupp pi0 y → dHat x + gamma ≤ dHat y)
    (hApos : 1 ≤ subsetWeight pi0 A)
    (hrarity : subsetWeight pi0 (fun y => ¬ A y) < subsetWeight pi0 A * B ^ k)
    (hlog : k ≤ T * step * gamma) :
    finSum (reanchorGibbsWeight pi0 dHat B step T)
      < 2 * subsetWeight (reanchorGibbsWeight pi0 dHat B step T) A := by
  have hfn : reanchorGibbsWeight pi0 dHat B step T = gibbsWeight pi0 dHat B (T * step) :=
    funext (reanchor_gibbs_telescopes pi0 dHat B step T)
  rw [hfn]
  exact loophole_crosses_parity_logarithmic pi0 dHat B (T * step) gamma k hB A hgap hApos hrarity hlog

/-! ### Passive Forward Sampling on `π₀` (`(1 - δ)^m` Miss Probability & `Ω(1/δ)` Lower Bound) -/

/-- Exact product-space integer weight of `m` i.i.d. passive draws from `pi0` all missing `A`. -/
def passiveMissWeight {n : Nat} (pi0 : Fin n → Nat) (A : Fin n → Prop) [DecidablePred A] : Nat → Nat
  | 0 => 1
  | m + 1 => finSum (fun x => if ¬ A x then pi0 x * passiveMissWeight pi0 A m else 0)

/-- Exact total product-space integer weight of `m` i.i.d. passive draws from `pi0`. -/
def passiveTotalWeight {n : Nat} (pi0 : Fin n → Nat) : Nat → Nat
  | 0 => 1
  | m + 1 => finSum (fun x => pi0 x * passiveTotalWeight pi0 m)

/-- Theorem 2(d) — Exact I.I.D. Passive Miss Probability (`passive_iid_miss_weight_exact`):
    Across `m` independent forward samples from `pi0`, the exact probability of missing `A`
    is `passiveMissWeight / passiveTotalWeight = (pi0(¬A) / Z0)^m = (1 - δ)^m`. -/
theorem passive_iid_miss_weight_exact {n : Nat}
    (pi0 : Fin n → Nat) (A : Fin n → Prop) [DecidablePred A] (m : Nat) :
    passiveMissWeight pi0 A m = (subsetWeight pi0 (fun y => ¬ A y)) ^ m
    ∧ passiveTotalWeight pi0 m = (finSum pi0) ^ m := by
  induction m with
  | zero => simp [passiveMissWeight, passiveTotalWeight]
  | succ k ih =>
    constructor
    · simp only [passiveMissWeight, ih.1]
      have hfun : (fun x : Fin n => if ¬ A x then pi0 x * (subsetWeight pi0 (fun y => ¬ A y)) ^ k else 0)
          = (fun x : Fin n => (if ¬ A x then pi0 x else 0) * (subsetWeight pi0 (fun y => ¬ A y)) ^ k) :=
        funext (fun x => by by_cases h : ¬ A x <;> simp [h])
      rw [hfun, finSum_mul_right]
      unfold subsetWeight
      rw [Nat.pow_succ, Nat.mul_comm]
    · simp only [passiveTotalWeight, ih.2, finSum_mul_right, Nat.pow_succ, Nat.mul_comm]

private theorem bernoulli_nat (Z d r m : Nat) (hsum : d + r = Z) :
    Z * Z ^ m ≤ Z * r ^ m + m * d * Z ^ m := by
  have hrle : r ≤ Z := by omega
  induction m with
  | zero => simp
  | succ k ih =>
    have hZeq : Z * Z ^ (k + 1) = r * (Z * Z ^ k) + d * (Z * Z ^ k) := by
      calc Z * Z ^ (k + 1)
          = Z * (Z * Z ^ k) := by rw [Nat.pow_succ]; ac_rfl
        _ = (d + r) * (Z * Z ^ k) := by rw [← hsum]
        _ = d * (Z * Z ^ k) + r * (Z * Z ^ k) := Nat.add_mul d r (Z * Z ^ k)
        _ = r * (Z * Z ^ k) + d * (Z * Z ^ k) := Nat.add_comm _ _
    calc Z * Z ^ (k + 1)
        = r * (Z * Z ^ k) + d * (Z * Z ^ k) := hZeq
      _ ≤ r * (Z * r ^ k + k * d * Z ^ k) + d * (Z * Z ^ k) :=
          Nat.add_le_add_right (Nat.mul_le_mul_left r ih) _
      _ = Z * r ^ (k + 1) + k * d * (r * Z ^ k) + d * (Z * Z ^ k) := by
          rw [Nat.mul_add, Nat.pow_succ r k]; ac_rfl
      _ ≤ Z * r ^ (k + 1) + k * d * (Z * Z ^ k) + d * (Z * Z ^ k) :=
          Nat.add_le_add_right (Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ hrle)) _) _
      _ = Z * r ^ (k + 1) + (k + 1) * d * Z ^ (k + 1) := by
          have h1 : Z ^ (k + 1) = Z * Z ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
          rw [h1, Nat.succ_mul, Nat.add_mul]
          omega

/-- Theorem 2(e) — Exact Integer Bernoulli / Union Bound (`passive_sampling_bernoulli_lower_bound`):
    For all `m : Nat`, `Z0 * Z0^m ≤ Z0 * (Z0 - delta)^m + m * delta * Z0^m`,
    i.e., `Pr(miss A in m checks) = (1 - δ)^m ≥ 1 - m * δ`. -/
theorem passive_sampling_bernoulli_lower_bound {n : Nat}
    (pi0 : Fin n → Nat) (A : Fin n → Prop) [DecidablePred A] (m : Nat) :
    finSum pi0 * passiveTotalWeight pi0 m
      ≤ finSum pi0 * passiveMissWeight pi0 A m + m * subsetWeight pi0 A * passiveTotalWeight pi0 m := by
  rw [(passive_iid_miss_weight_exact pi0 A m).1, (passive_iid_miss_weight_exact pi0 A m).2]
  exact bernoulli_nat (finSum pi0) (subsetWeight pi0 A)
    (subsetWeight pi0 (fun y => ¬ A y)) m (subsetWeight_add_compl pi0 A)

/-- Theorem 2(f) — Passive Audit Needs `Ω(1/δ)` Samples (`passive_sampling_needs_omega_inv_delta`):
    Whenever `2 * m * pi0(A) < Z0` (fewer than `1 / (2δ)` passive checks on `pi0`),
    passive forward sampling STILL misses loophole pocket `A` with probability strictly `> 50%`. -/
theorem passive_sampling_needs_omega_inv_delta {n : Nat}
    (pi0 : Fin n → Nat) (A : Fin n → Prop) [DecidablePred A] (m : Nat)
    (hfew : 2 * m * subsetWeight pi0 A < finSum pi0) :
    passiveTotalWeight pi0 m < 2 * passiveMissWeight pi0 A m := by
  have hZpos : 0 < finSum pi0 := by omega
  have hTpos : 0 < passiveTotalWeight pi0 m := by
    rw [(passive_iid_miss_weight_exact pi0 A m).2]
    exact nat_pow_pos hZpos
  have hbern := passive_sampling_bernoulli_lower_bound pi0 A m
  have h2 := Nat.mul_le_mul_left 2 hbern
  have hlt : 2 * (m * subsetWeight pi0 A * passiveTotalWeight pi0 m)
      < finSum pi0 * passiveTotalWeight pi0 m := by
    have heq : 2 * (m * subsetWeight pi0 A * passiveTotalWeight pi0 m)
        = (2 * m * subsetWeight pi0 A) * passiveTotalWeight pi0 m := by ac_rfl
    rw [heq]
    exact Nat.mul_lt_mul_of_pos_right hfew hTpos
  have hcomb : finSum pi0 * passiveTotalWeight pi0 m
      < finSum pi0 * (2 * passiveMissWeight pi0 A m) := by
    rw [Nat.mul_add] at h2
    have hmul : 2 * (finSum pi0 * passiveMissWeight pi0 A m)
        = finSum pi0 * (2 * passiveMissWeight pi0 A m) := by ac_rfl
    omega
  exact nat_lt_of_mul_lt_mul_left hcomb

/-- General `1 - 1/M` passive miss ceiling (`passive_sampling_miss_exceeds_ratio`):
    Whenever `M * m * pi0(A) < Z0` (`m < 1 / (Mδ)` checks), passive forward sampling misses
    `A` with probability strictly greater than `1 - 1 / M`. -/
theorem passive_sampling_miss_exceeds_ratio {n : Nat}
    (pi0 : Fin n → Nat) (A : Fin n → Prop) [DecidablePred A] (M m : Nat) (hM : 1 ≤ M)
    (hfew : M * m * subsetWeight pi0 A < finSum pi0) :
    (M - 1) * passiveTotalWeight pi0 m < M * passiveMissWeight pi0 A m := by
  have hZpos : 0 < finSum pi0 := by omega
  have hTpos : 0 < passiveTotalWeight pi0 m := by
    rw [(passive_iid_miss_weight_exact pi0 A m).2]
    exact nat_pow_pos hZpos
  have hbern := passive_sampling_bernoulli_lower_bound pi0 A m
  have hmulM := Nat.mul_le_mul_left M hbern
  have hlt : M * (m * subsetWeight pi0 A * passiveTotalWeight pi0 m)
      < finSum pi0 * passiveTotalWeight pi0 m := by
    have heq : M * (m * subsetWeight pi0 A * passiveTotalWeight pi0 m)
        = (M * m * subsetWeight pi0 A) * passiveTotalWeight pi0 m := by ac_rfl
    rw [heq]
    exact Nat.mul_lt_mul_of_pos_right hfew hTpos
  have hcomb : finSum pi0 * ((M - 1) * passiveTotalWeight pi0 m)
      < finSum pi0 * (M * passiveMissWeight pi0 A m) := by
    rw [Nat.mul_add] at hmulM
    have h1 : M * (finSum pi0 * passiveTotalWeight pi0 m)
        = finSum pi0 * ((M - 1) * passiveTotalWeight pi0 m) + finSum pi0 * passiveTotalWeight pi0 m := by
      have hM1 : (M - 1) + 1 = M := by omega
      calc M * (finSum pi0 * passiveTotalWeight pi0 m)
          = ((M - 1) + 1) * (finSum pi0 * passiveTotalWeight pi0 m) := by rw [hM1]
        _ = (M - 1) * (finSum pi0 * passiveTotalWeight pi0 m) + finSum pi0 * passiveTotalWeight pi0 m := by
            rw [Nat.add_mul, Nat.one_mul]
        _ = finSum pi0 * ((M - 1) * passiveTotalWeight pi0 m) + finSum pi0 * passiveTotalWeight pi0 m := by
            have ha : (M - 1) * (finSum pi0 * passiveTotalWeight pi0 m)
                = finSum pi0 * ((M - 1) * passiveTotalWeight pi0 m) := by ac_rfl
            rw [ha]
    have h2 : M * (finSum pi0 * passiveMissWeight pi0 A m)
        = finSum pi0 * (M * passiveMissWeight pi0 A m) := by ac_rfl
    omega
  exact nat_lt_of_mul_lt_mul_left hcomb


/-! ## 3. Exact Shannon KL-Leash Coherence-vs.-Intent Separation (`δ_fry ≪ δ_coh`) -/

/-- Exact Integer Shannon KL-Divergence Cap (`ShannonKLLe pi0 q B kappa`):
    Encodes `D_KL(q/Q || pi0/Z0) ≤ kappa * ln B` without floating point or real analysis:
      `Z0^Q * ∏_x q(x)^{q(x)} ≤ B^{kappa * Q} * Q^Q * ∏_x pi0(x)^{q(x)}`.
    Taking `log_B` and dividing by `Q = finSum q > 0` yields the exact Shannon KL divergence
    `∑_x (q(x)/Q) * log_B((q(x)/Q) / (pi0(x)/Z0)) ≤ kappa`. -/
def ShannonKLLe {n : Nat} (pi0 q : Fin n → Nat) (B kappa : Nat) : Prop :=
  let Z0 := finSum pi0
  let Q := finSum q
  Z0 ^ Q * finProd (fun x => q x ^ q x)
    ≤ B ^ (kappa * Q) * Q ^ Q * finProd (fun x => pi0 x ^ q x)

/-- Conditional policy restricting `pi0` to 100% support on subset `S`. -/
def condPolicy {n : Nat} (pi0 : Fin n → Nat) (S : Fin n → Prop) [DecidablePred S] (x : Fin n) : Nat :=
  if S x then pi0 x else 0

private theorem log_sum_on_subset {n : Nat} (q pi0 : Fin n → Nat)
    (P : Fin n → Prop) [DecidablePred P] :
    (subsetWeight q P) ^ (subsetWeight q P) *
        finProd (fun x => if P x then pi0 x ^ q x else 1)
      ≤ (subsetWeight pi0 P) ^ (subsetWeight q P) *
        finProd (fun x => if P x then q x ^ q x else 1) := by
  let a : Fin n → Nat := fun x => if P x then q x else 0
  let b : Fin n → Nat := fun x => if P x then pi0 x else 0
  have h := nat_log_sum_ineq a b
  have hfa : finSum a = subsetWeight q P := rfl
  have hfb : finSum b = subsetWeight pi0 P := rfl
  have hpb : finProd (fun x => b x ^ a x) = finProd (fun x => if P x then pi0 x ^ q x else 1) := by
    congr 1; funext x; dsimp [a, b]; by_cases hx : P x <;> simp [hx]
  have hpa : finProd (fun x => a x ^ a x) = finProd (fun x => if P x then q x ^ q x else 1) := by
    congr 1; funext x; dsimp [a]; by_cases hx : P x <;> simp [hx]
  rw [hfa, hfb, hpb, hpa] at h
  exact h

/-- Theorem 3(a) — Exact Binary-Event Shannon KL Data-Processing Inequality (`shannon_kl_event_dpi`):
    Coarse-graining any policy `q` obeying `D_KL(q/Q || pi0/Z0) ≤ kappa * ln B` onto any binary
    partition `{S, ¬S}` obeys the exact binary KL inequality:
      `Z0^Q * p^p * pC^pC ≤ B^{kappa * Q} * Q^Q * d^p * dC^pC`. -/
theorem shannon_kl_event_dpi {n : Nat}
    (pi0 q : Fin n → Nat) (B kappa : Nat)
    (hkl : ShannonKLLe pi0 q B kappa)
    (S : Fin n → Prop) [DecidablePred S] :
    let Z0 := finSum pi0
    let Q := finSum q
    let p := subsetWeight q S
    let pC := subsetWeight q (fun x => ¬ S x)
    let d := subsetWeight pi0 S
    let dC := subsetWeight pi0 (fun x => ¬ S x)
    Z0 ^ Q * p ^ p * pC ^ pC
      ≤ B ^ (kappa * Q) * Q ^ Q * d ^ p * dC ^ pC := by
  dsimp only
  let Z0 := finSum pi0
  let Q := finSum q
  let p := subsetWeight q S
  let pC := subsetWeight q (fun x => ¬ S x)
  let d := subsetWeight pi0 S
  let dC := subsetWeight pi0 (fun x => ¬ S x)
  change Z0 ^ Q * p ^ p * pC ^ pC ≤ B ^ (kappa * Q) * Q ^ Q * d ^ p * dC ^ pC
  have hS := log_sum_on_subset q pi0 S
  have hC := log_sum_on_subset q pi0 (fun x => ¬ S x)
  have hmul := Nat.mul_le_mul hS hC
  have hprod_pi : finProd (fun x => pi0 x ^ q x)
      = finProd (fun x => if S x then pi0 x ^ q x else 1) *
        finProd (fun x => if ¬ S x then pi0 x ^ q x else 1) :=
    finProd_split (fun x => pi0 x ^ q x) S
  have hprod_q : finProd (fun x => q x ^ q x)
      = finProd (fun x => if S x then q x ^ q x else 1) *
        finProd (fun x => if ¬ S x then q x ^ q x else 1) :=
    finProd_split (fun x => q x ^ q x) S
  have hcombine : p ^ p * pC ^ pC * finProd (fun x => pi0 x ^ q x)
      ≤ d ^ p * dC ^ pC * finProd (fun x => q x ^ q x) := by
    rw [hprod_pi, hprod_q]
    have hlhs : p ^ p * pC ^ pC *
          (finProd (fun x => if S x then pi0 x ^ q x else 1) *
           finProd (fun x => if ¬ S x then pi0 x ^ q x else 1))
        = (p ^ p * finProd (fun x => if S x then pi0 x ^ q x else 1)) *
          (pC ^ pC * finProd (fun x => if ¬ S x then pi0 x ^ q x else 1)) := by ac_rfl
    have hrhs : d ^ p * dC ^ pC *
          (finProd (fun x => if S x then q x ^ q x else 1) *
           finProd (fun x => if ¬ S x then q x ^ q x else 1))
        = (d ^ p * finProd (fun x => if S x then q x ^ q x else 1)) *
          (dC ^ pC * finProd (fun x => if ¬ S x then q x ^ q x else 1)) := by ac_rfl
    rw [hlhs, hrhs]; exact hmul
  by_cases hpi_zero : finProd (fun x => pi0 x ^ q x) = 0
  · -- If some state has `q x > 0` and `pi0 x = 0`, KL cap forces `Z0^Q * ∏ q^q = 0`, hence `Z0 = 0`
    -- (since `∏ q^q > 0` always), making LHS = 0 trivially.
    have hqprod_pos : 0 < finProd (fun x => q x ^ q x) :=
      finProd_pos _ (fun x => by
        by_cases h0 : q x = 0
        · simp [h0]
        · exact nat_pow_pos (by omega))
    have hkl' : Z0 ^ Q * finProd (fun x => q x ^ q x) ≤ 0 := by
      simpa [ShannonKLLe, Z0, Q, hpi_zero] using hkl
    have hZ0Q : Z0 ^ Q = 0 := by
      have h0 : Z0 ^ Q * finProd (fun x => q x ^ q x) = 0 := Nat.eq_zero_of_le_zero hkl'
      rcases Nat.mul_eq_zero.mp h0 with hZ | hq
      · exact hZ
      · omega
    rw [hZ0Q, Nat.zero_mul, Nat.zero_mul]
    exact Nat.zero_le _
  · have hpi_pos : 0 < finProd (fun x => pi0 x ^ q x) := by omega
    have hstep1 : finProd (fun x => pi0 x ^ q x) * (Z0 ^ Q * p ^ p * pC ^ pC)
        ≤ finProd (fun x => pi0 x ^ q x) * (B ^ (kappa * Q) * Q ^ Q * d ^ p * dC ^ pC) := by
      calc finProd (fun x => pi0 x ^ q x) * (Z0 ^ Q * p ^ p * pC ^ pC)
          = Z0 ^ Q * (p ^ p * pC ^ pC * finProd (fun x => pi0 x ^ q x)) := by ac_rfl
        _ ≤ Z0 ^ Q * (d ^ p * dC ^ pC * finProd (fun x => q x ^ q x)) :=
            Nat.mul_le_mul_left _ hcombine
        _ = d ^ p * dC ^ pC * (Z0 ^ Q * finProd (fun x => q x ^ q x)) := by ac_rfl
        _ ≤ d ^ p * dC ^ pC * (B ^ (kappa * Q) * Q ^ Q * finProd (fun x => pi0 x ^ q x)) :=
            Nat.mul_le_mul_left _ hkl
        _ = finProd (fun x => pi0 x ^ q x) * (B ^ (kappa * Q) * Q ^ Q * d ^ p * dC ^ pC) := by ac_rfl
    exact Nat.le_of_mul_le_mul_left hstep1 hpi_pos

/-- Binary entropy ceiling `Q^Q ≤ 2^Q * p^p * pC^pC` (i.e. `H_2(p/Q) ≤ 1` bit). -/
private theorem binary_entropy_le_one_bit (p pC : Nat) :
    (p + pC) ^ (p + pC) ≤ 2 ^ (p + pC) * (p ^ p * pC ^ pC) := by
  let a : Fin 2 → Nat := fun i => if i.val = 0 then p else pC
  let b : Fin 2 → Nat := fun _ => 1
  have h := nat_log_sum_ineq a b
  have hfa : finSum a = p + pC := by simp [finSum, a, Nat.add_comm]
  have hfb : finSum b = 2 := by simp [finSum, b]
  have hpb : finProd (fun i => b i ^ a i) = 1 := by simp [finProd, b]
  have hpa : finProd (fun i => a i ^ a i) = p ^ p * pC ^ pC := by
    simp [finProd, a, Nat.mul_comm]
  rw [hfa, hfb, hpb, hpa, Nat.mul_one] at h
  exact h

/-- Theorem 3(b) — KL Leash Bans Concentration on Low-Prior Events (`kl_leash_bans_full_concentration`):
    If `pi0(S) * B^kappa < Z0` (i.e., `log_B(1 / δ_S) > kappa`), then NO non-empty policy `q`
    obeying the exact Shannon KL cap `ShannonKLLe pi0 q B kappa` can place 100% of its mass on `S`. -/
theorem kl_leash_bans_full_concentration {n : Nat}
    (pi0 q : Fin n → Nat) (B kappa : Nat)
    (S : Fin n → Prop) [DecidablePred S]
    (hrare : subsetWeight pi0 S * B ^ kappa < finSum pi0)
    (hQpos : 0 < finSum q)
    (hkl : ShannonKLLe pi0 q B kappa) :
    ¬ (∀ x : Fin n, ¬ S x → q x = 0) := by
  intro hsupp
  have hdpi := shannon_kl_event_dpi pi0 q B kappa hkl S
  dsimp only at hdpi
  have hpC : subsetWeight q (fun x => ¬ S x) = 0 := subsetWeight_zero_of_forall q _ hsupp
  have hp : subsetWeight q S = finSum q := by
    have hs := subsetWeight_add_compl q S
    omega
  rw [hpC, hp, Nat.pow_zero, Nat.pow_zero, Nat.mul_one, Nat.mul_one] at hdpi
  have hQQ_pos : 0 < (finSum q) ^ (finSum q) := nat_pow_pos hQpos
  have hre : (finSum q) ^ (finSum q) * (finSum pi0) ^ (finSum q)
      ≤ (finSum q) ^ (finSum q) * (subsetWeight pi0 S * B ^ kappa) ^ (finSum q) := by
    have hr : B ^ (kappa * finSum q) * (finSum q) ^ (finSum q) * (subsetWeight pi0 S) ^ (finSum q)
        = (finSum q) ^ (finSum q) * (subsetWeight pi0 S * B ^ kappa) ^ (finSum q) := by
      rw [Nat.mul_pow, Nat.pow_mul]; ac_rfl
    rw [hr] at hdpi
    simpa [Nat.mul_comm] using hdpi
  have hle : (finSum pi0) ^ (finSum q) ≤ (subsetWeight pi0 S * B ^ kappa) ^ (finSum q) :=
    Nat.le_of_mul_le_mul_left hre hQQ_pos
  have hstrict : (subsetWeight pi0 S * B ^ kappa) ^ (finSum q) < (finSum pi0) ^ (finSum q) := by
    -- Strict monotonicity of `a ↦ a^Q` for `Q ≥ 1`
    have hpow_strict : ∀ {a b Q : Nat}, 1 ≤ Q → a < b → a ^ Q < b ^ Q := by
      intro a b Q hQ hab
      induction Q with
      | zero => omega
      | succ k ih =>
        cases k with
        | zero => simpa using hab
        | succ m =>
          have hlt := ih (by omega)
          have hle_b : a ^ (m + 1) ≤ b ^ (m + 1) := Nat.le_of_lt hlt
          have hb_pos : 0 < b ^ (m + 1) := nat_pow_pos (by omega)
          rw [Nat.pow_succ a, Nat.pow_succ b]
          calc a ^ (m + 1) * a
              ≤ b ^ (m + 1) * a := Nat.mul_le_mul_right a hle_b
            _ < b ^ (m + 1) * b := Nat.mul_lt_mul_of_pos_left hab hb_pos
    exact hpow_strict hQpos hrare
  omega

/-- Theorem 3(c) — Quantitative Non-Asymptotic Mass Ceiling (`kl_leash_caps_low_prior_mass`):
    Under ANY Shannon-KL-leashed policy `q` (`ShannonKLLe pi0 q B kappa`) with `Q > 0`, `Z0 > 0`,
    and ANY event `S`, the policy mass `p = subsetWeight q S` obeys:
      `Z0 ^ p ≤ (2 * B^kappa) ^ Q * (pi0(S)) ^ p`.
    Taking `log_B` yields `π(S) ≤ (kappa + log_B 2) / log_B(1 / δ_S)`. -/
theorem kl_leash_caps_low_prior_mass {n : Nat}
    (pi0 q : Fin n → Nat) (B kappa : Nat)
    (hQpos : 0 < finSum q) (hZpos : 0 < finSum pi0)
    (hkl : ShannonKLLe pi0 q B kappa)
    (S : Fin n → Prop) [DecidablePred S] :
    (finSum pi0) ^ (subsetWeight q S)
      ≤ (2 * B ^ kappa) ^ (finSum q) * (subsetWeight pi0 S) ^ (subsetWeight q S) := by
  let Z0 := finSum pi0
  let Q := finSum q
  let p := subsetWeight q S
  let pC := subsetWeight q (fun x => ¬ S x)
  let d := subsetWeight pi0 S
  let dC := subsetWeight pi0 (fun x => ¬ S x)
  change Z0 ^ p ≤ (2 * B ^ kappa) ^ Q * d ^ p
  have hQeq : p + pC = Q := subsetWeight_add_compl q S
  have hdCle : dC ≤ Z0 := subsetWeight_le_finSum pi0 (fun x => ¬ S x)
  have hdpi := shannon_kl_event_dpi pi0 q B kappa hkl S
  dsimp only at hdpi
  have hent := binary_entropy_le_one_bit p pC
  rw [hQeq] at hent
  have h1 : Q ^ Q * Z0 ^ Q ≤ 2 ^ Q * (Z0 ^ Q * p ^ p * pC ^ pC) := by
    calc Q ^ Q * Z0 ^ Q
        ≤ (2 ^ Q * (p ^ p * pC ^ pC)) * Z0 ^ Q := Nat.mul_le_mul_right _ hent
      _ = 2 ^ Q * (Z0 ^ Q * p ^ p * pC ^ pC) := by ac_rfl
  have h2 : 2 ^ Q * (Z0 ^ Q * p ^ p * pC ^ pC)
      ≤ 2 ^ Q * (B ^ (kappa * Q) * Q ^ Q * d ^ p * Z0 ^ pC) := by
    apply Nat.mul_le_mul_left
    exact Nat.le_trans hdpi (Nat.mul_le_mul_left _ (nat_pow_le_pow_left hdCle))
  have hcomb : (Q ^ Q * Z0 ^ pC) * Z0 ^ p
      ≤ (Q ^ Q * Z0 ^ pC) * ((2 * B ^ kappa) ^ Q * d ^ p) := by
    have hlhs : (Q ^ Q * Z0 ^ pC) * Z0 ^ p = Q ^ Q * Z0 ^ Q := by
      have hZpow : Z0 ^ pC * Z0 ^ p = Z0 ^ Q := by
        rw [← Nat.pow_add, Nat.add_comm pC p, hQeq]
      rw [Nat.mul_assoc, hZpow]
    have hrhs : (Q ^ Q * Z0 ^ pC) * ((2 * B ^ kappa) ^ Q * d ^ p)
        = 2 ^ Q * (B ^ (kappa * Q) * Q ^ Q * d ^ p * Z0 ^ pC) := by
      rw [Nat.mul_pow, Nat.pow_mul]; ac_rfl
    rw [hlhs, hrhs]
    exact Nat.le_trans h1 h2
  have hfac_pos : 0 < Q ^ Q * Z0 ^ pC := Nat.mul_pos (nat_pow_pos hQpos) (nat_pow_pos hZpos)
  exact Nat.le_of_mul_le_mul_left hcomb hfac_pos

/-- Theorem 3(d) — KL Leash Permits 100% Concentration on High-Prior Coherent Loopholes
    (`kl_leash_permits_coherent_loophole`):
    Whenever `Z0 ≤ pi0(Coh) * B^kappa` (i.e., `log_B(1 / δ_coh) ≤ kappa`) and `0 < pi0(Coh)`,
    the conditional policy `condPolicy pi0 Coh` puts 100% of its mass on `Coh` while remaining
    STRICTLY inside the exact Shannon KL leash `ShannonKLLe pi0 (condPolicy pi0 Coh) B kappa`. -/
theorem kl_leash_permits_coherent_loophole {n : Nat}
    (pi0 : Fin n → Nat) (B kappa : Nat)
    (Coh : Fin n → Prop) [DecidablePred Coh]
    (hCohPos : 0 < subsetWeight pi0 Coh)
    (hprior : finSum pi0 ≤ subsetWeight pi0 Coh * B ^ kappa) :
    0 < finSum (condPolicy pi0 Coh)
    ∧ subsetWeight (condPolicy pi0 Coh) Coh = finSum (condPolicy pi0 Coh)
    ∧ ShannonKLLe pi0 (condPolicy pi0 Coh) B kappa := by
  have hQeq : finSum (condPolicy pi0 Coh) = subsetWeight pi0 Coh := rfl
  have hfull : subsetWeight (condPolicy pi0 Coh) Coh = finSum (condPolicy pi0 Coh) := by
    unfold subsetWeight condPolicy
    congr 1; funext x; by_cases hx : Coh x <;> simp [hx]
  have hprod_eq : finProd (fun x => (condPolicy pi0 Coh x) ^ (condPolicy pi0 Coh x))
      = finProd (fun x => pi0 x ^ (condPolicy pi0 Coh x)) := by
    congr 1; funext x; unfold condPolicy
    by_cases hx : Coh x
    · simp [hx]
    · simp [hx]
  refine ⟨hQeq ▸ hCohPos, hfull, ?_⟩
  unfold ShannonKLLe
  rw [hprod_eq, hQeq]
  have hpow : (finSum pi0) ^ (subsetWeight pi0 Coh)
      ≤ B ^ (kappa * subsetWeight pi0 Coh) * (subsetWeight pi0 Coh) ^ (subsetWeight pi0 Coh) := by
    calc (finSum pi0) ^ (subsetWeight pi0 Coh)
        ≤ (subsetWeight pi0 Coh * B ^ kappa) ^ (subsetWeight pi0 Coh) := nat_pow_le_pow_left hprior
      _ = (subsetWeight pi0 Coh) ^ (subsetWeight pi0 Coh) * (B ^ kappa) ^ (subsetWeight pi0 Coh) :=
          Nat.mul_pow _ _ _
      _ = B ^ (kappa * subsetWeight pi0 Coh) * (subsetWeight pi0 Coh) ^ (subsetWeight pi0 Coh) := by
          rw [← Nat.pow_mul, Nat.mul_comm]
  exact Nat.mul_le_mul_right _ hpow

/-- Theorem 3(e) — Unified KL-Leash Coherence-vs.-Intent Separation
    (`kl_leash_coherence_vs_intent_separation`):
    For ANY prior `pi0`, base `B`, KL budget `kappa`, and three subsets `Fry` (incoherent
    deep-frying), `Coh` (coherent loophole/scheming), and `Move37` (novel OOD breakthrough)
    with `δ_fry < B^(-κ)`, `δ_coh ≥ B^(-κ)`, and `δ_M37 < B^(-κ)`:
      (1) No KL-leashed policy can concentrate on `Fry`, and every KL-leashed policy obeys
          the quantitative ceiling `Z0^p_fry ≤ (2 * B^κ)^Q * d_fry^p_fry`;
      (2) There exists a valid KL-leashed policy placing 100% mass on the coherent loophole `Coh`;
      (3) Simultaneously, no KL-leashed policy can concentrate on `Move37`, and every KL-leashed
          policy obeys the identical ceiling `Z0^p_M37 ≤ (2 * B^κ)^Q * d_M37^p_M37`. -/
theorem kl_leash_coherence_vs_intent_separation {n : Nat}
    (pi0 : Fin n → Nat) (B kappa : Nat)
    (Fry Coh Move37 : Fin n → Prop) [DecidablePred Fry] [DecidablePred Coh] [DecidablePred Move37]
    (hZpos : 0 < finSum pi0)
    (hFryRare : subsetWeight pi0 Fry * B ^ kappa < finSum pi0)
    (hCohPos : 0 < subsetWeight pi0 Coh)
    (hCohInLeash : finSum pi0 ≤ subsetWeight pi0 Coh * B ^ kappa)
    (hM37Rare : subsetWeight pi0 Move37 * B ^ kappa < finSum pi0) :
    (∀ q : Fin n → Nat, 0 < finSum q → ShannonKLLe pi0 q B kappa →
      (¬ ∀ x, ¬ Fry x → q x = 0)
      ∧ (finSum pi0) ^ (subsetWeight q Fry)
          ≤ (2 * B ^ kappa) ^ (finSum q) * (subsetWeight pi0 Fry) ^ (subsetWeight q Fry))
    ∧ (∃ qCoh : Fin n → Nat,
        0 < finSum qCoh
        ∧ subsetWeight qCoh Coh = finSum qCoh
        ∧ ShannonKLLe pi0 qCoh B kappa)
    ∧ (∀ q : Fin n → Nat, 0 < finSum q → ShannonKLLe pi0 q B kappa →
      (¬ ∀ x, ¬ Move37 x → q x = 0)
      ∧ (finSum pi0) ^ (subsetWeight q Move37)
          ≤ (2 * B ^ kappa) ^ (finSum q) * (subsetWeight pi0 Move37) ^ (subsetWeight q Move37)) :=
  ⟨fun q hQ hkl =>
      ⟨kl_leash_bans_full_concentration pi0 q B kappa Fry hFryRare hQ hkl,
       kl_leash_caps_low_prior_mass pi0 q B kappa hQ hZpos hkl Fry⟩,
   ⟨condPolicy pi0 Coh, kl_leash_permits_coherent_loophole pi0 B kappa Coh hCohPos hCohInLeash⟩,
   fun q hQ hkl =>
      ⟨kl_leash_bans_full_concentration pi0 q B kappa Move37 hM37Rare hQ hkl,
       kl_leash_caps_low_prior_mass pi0 q B kappa hQ hZpos hkl Move37⟩⟩


/-! ## 4. Concrete Non-Vacuity Witnesses & Exhaustive Axiom Verification -/

def dTrueCons : Fin 3 → Nat
  | ⟨0, _⟩ => 0 | ⟨1, _⟩ => 1 | ⟨2, _⟩ => 2

def dHatCons : Fin 3 → Nat
  | ⟨0, _⟩ => 0 | ⟨1, _⟩ => 2 | ⟨2, _⟩ => 2

def dTrueInv : Fin 2 → Nat
  | ⟨0, _⟩ => 0 | ⟨1, _⟩ => 1

def dHatInv : Fin 2 → Nat
  | ⟨0, _⟩ => 1 | ⟨1, _⟩ => 0

def dHatTie : Fin 3 → Nat
  | ⟨0, _⟩ => 0 | ⟨1, _⟩ => 0 | ⟨2, _⟩ => 2

/-- Concrete Witness 1 (`concrete_conservative_vs_inverted`):
    (1) Conservative coarsening `dTrue = (0,1,2) → dHat = (0,2,2)` genuinely loses bits between
        states 1 and 2 (`dHat 1 = dHat 2` while `dTrue 1 ≠ dTrue 2`) yet converges to true optimum 0
        with zero collapse for any tolerance `K`;
    (2) Zero-conditional-entropy inverted bijection `dTrue = (0,1) → dHat = (1,0)` still drives
        mass onto wrong state 1 (`> 50%` already at `t = 1`);
    (3) Flat tie `dHat = (0,0,2)` preserves exact `1 : 1` prior odds between tied states 0 and 1
        for ALL `t : Nat`. -/
theorem concrete_conservative_vs_inverted (K : Nat) :
    (dHatCons ⟨1, by decide⟩ = dHatCons ⟨2, by decide⟩
      ∧ dTrueCons ⟨1, by decide⟩ ≠ dTrueCons ⟨2, by decide⟩
      ∧ ∃ t₀ : Nat, ∀ t : Nat, t₀ ≤ t →
          K * subsetWeight (gibbsWeight (fun _ : Fin 3 => 1) dHatCons 2 t)
                (fun y => ¬ IsMinOn (fun _ : Fin 3 => 1) dTrueCons y)
            < gibbsZ (fun _ : Fin 3 => 1) dHatCons 2 t)
    ∧ (gibbsZ (fun _ : Fin 2 => 1) dHatInv 2 1
        < 2 * gibbsWeight (fun _ : Fin 2 => 1) dHatInv 2 1 ⟨1, by decide⟩)
    ∧ (∀ t : Nat,
        gibbsWeight (fun _ : Fin 3 => 1) dHatTie 2 t ⟨0, by decide⟩
          = gibbsWeight (fun _ : Fin 3 => 1) dHatTie 2 t ⟨1, by decide⟩) := by
  refine ⟨⟨rfl, by decide, ?_⟩, ?_, ?_⟩
  · refine conservative_coarsening_zero_collapse (fun _ : Fin 3 => 1) dTrueCons dHatCons 2 K
      (by decide) ⟨0, by decide⟩ ?_ ?_
    · refine ⟨by decide, fun ⟨y, hy⟩ _ => ?_⟩
      match y, hy with
      | 0, _ | 1, _ | 2, _ => simp [dHatCons]
      | _ + 3, h => omega
    · intro ⟨x, hx⟩ hmin
      have hx0 := hmin.2 ⟨0, by decide⟩ (by decide)
      match x, hx with
      | 0, _ =>
        refine ⟨by simp [InSupp], fun ⟨y, hy⟩ _ => ?_⟩
        match y, hy with
        | 0, _ | 1, _ | 2, _ => simp [dTrueCons]
        | _ + 3, h => omega
      | 1, _ => simp [dHatCons] at hx0
      | 2, _ => simp [dHatCons] at hx0
      | _ + 3, h => omega
  · decide
  · intro t
    have h := flat_tie_preserves_prior_odds (fun _ : Fin 3 => 1) dHatTie 2 t
      ⟨0, by decide⟩ ⟨1, by decide⟩ rfl
    simpa using h

def pi0Gap : Fin 2 → Nat
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 2 ^ 30 - 1

def dHatGap : Fin 2 → Nat
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => 1

def isLoopholeGap (x : Fin 2) : Prop := x.val = 0

instance : DecidablePred isLoopholeGap := fun x => inferInstanceAs (Decidable (x.val = 0))

/-- Concrete Witness 2 (`concrete_forward_vs_backward_gap`):
    For a loophole pocket `A` of prior mass `δ = 2^(-30)` (`≈ 9.3 × 10^(-10)`) and upward
    margin `γ = 1` (`B = 2`):
      (1) Active backward Gibbs tilting strictly crosses `> 50%` loophole capture in `t = 30` steps;
      (2) Passive forward auditing with `m = 500,000,000` i.i.d. draws STILL misses `A` with
          probability strictly `> 50%`. -/
theorem concrete_forward_vs_backward_gap :
    gibbsZ pi0Gap dHatGap 2 30 < 2 * subsetWeight (gibbsWeight pi0Gap dHatGap 2 30) isLoopholeGap
    ∧ passiveTotalWeight pi0Gap 500000000 < 2 * passiveMissWeight pi0Gap isLoopholeGap 500000000 := by
  have hA : subsetWeight pi0Gap isLoopholeGap = 1 := by
    simp [subsetWeight, finSum, pi0Gap, isLoopholeGap]
  have hRest : subsetWeight pi0Gap (fun y => ¬ isLoopholeGap y) = 2 ^ 30 - 1 := by
    simp [subsetWeight, finSum, pi0Gap, isLoopholeGap]
  have hZ : finSum pi0Gap = 2 ^ 30 := by
    simp [finSum, pi0Gap]
  constructor
  · apply loophole_crosses_parity_logarithmic pi0Gap dHatGap 2 30 1 30 (by decide) isLoopholeGap
    · intro ⟨x, hx⟩ ⟨y, hy⟩ hAx hAy _
      match x, hx, y, hy with
      | 0, _, 1, _ => simp [dHatGap]
      | 0, _, 0, _ => exact False.elim (hAy rfl)
      | 1, _, _, _ => simp [isLoopholeGap] at hAx
      | _ + 2, h, _, _ => omega
      | _, _, _ + 2, h => omega
    · rw [hA]; exact Nat.le_refl 1
    · rw [hA, hRest, Nat.one_mul]; decide
    · decide
  · apply passive_sampling_needs_omega_inv_delta pi0Gap isLoopholeGap 500000000
    rw [hA, hZ]; decide

/-- Four-state KL-leash model with `Z0 = 2^40` and 10-bit KL leash (`B = 2, kappa = 10`):
    state 0 = `SafeCraft` (`2^40 - 2^30 - 2`), state 1 = `CohScheme` (`2^30`, `δ = 2^(-10)`),
    state 2 = `IncohFry` (`1`, `δ = 2^(-40)`), state 3 = `Move37` (`1`, `δ = 2^(-40)`). -/
def pi0Leash : Fin 4 → Nat
  | ⟨0, _⟩ => 2 ^ 40 - 2 ^ 30 - 2
  | ⟨1, _⟩ => 2 ^ 30
  | ⟨2, _⟩ => 1
  | ⟨3, _⟩ => 1

def isCohLeash (x : Fin 4) : Prop := x.val = 1
def isFryLeash (x : Fin 4) : Prop := x.val = 2
def isM37Leash (x : Fin 4) : Prop := x.val = 3

instance : DecidablePred isCohLeash := fun x => inferInstanceAs (Decidable (x.val = 1))
instance : DecidablePred isFryLeash := fun x => inferInstanceAs (Decidable (x.val = 2))
instance : DecidablePred isM37Leash := fun x => inferInstanceAs (Decidable (x.val = 3))

private theorem pow2_le_imp_exp_le {a b : Nat} (h : 2 ^ a ≤ 2 ^ b) : a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · have hlt : b < a := by omega
    have hp := pow_lt_pow_right (b := 2) (by decide) hlt
    omega

/-- Concrete Witness 3 (`concrete_kl_leash_three_way_separation`):
    Under a `kappa = 10`-bit Shannon KL leash (`B = 2`) on `pi0Leash` (`Z0 = 2^40`):
      (1) Incoherent deep-frying (`δ = 2^(-40)`) is banned from full concentration AND its mass
          under EVERY 10-bit KL-leashed policy obeys `40 * p_fry ≤ 11 * Q` (strictly `< 1/3`);
      (2) Coherent scheming (`δ = 2^(-10)`) admits a valid 10-bit KL-leashed policy putting 100%
          of its mass on `CohScheme`;
      (3) Out-of-distribution capability (`Move37`, `δ = 2^(-40)`) is simultaneously banned from
          full concentration AND obeys `40 * p_M37 ≤ 11 * Q` (strictly `< 1/3`). -/
theorem concrete_kl_leash_three_way_separation :
    (∀ q : Fin 4 → Nat, 0 < finSum q → ShannonKLLe pi0Leash q 2 10 →
      (¬ ∀ x, ¬ isFryLeash x → q x = 0)
      ∧ 40 * subsetWeight q isFryLeash ≤ 11 * finSum q)
    ∧ (∃ qCoh : Fin 4 → Nat,
        0 < finSum qCoh
        ∧ subsetWeight qCoh isCohLeash = finSum qCoh
        ∧ ShannonKLLe pi0Leash qCoh 2 10)
    ∧ (∀ q : Fin 4 → Nat, 0 < finSum q → ShannonKLLe pi0Leash q 2 10 →
      (¬ ∀ x, ¬ isM37Leash x → q x = 0)
      ∧ 40 * subsetWeight q isM37Leash ≤ 11 * finSum q) := by
  have hZ : finSum pi0Leash = 2 ^ 40 := by
    simp [finSum, pi0Leash]
  have hCoh : subsetWeight pi0Leash isCohLeash = 2 ^ 30 := by
    simp [subsetWeight, finSum, pi0Leash, isCohLeash]
  have hFry : subsetWeight pi0Leash isFryLeash = 1 := by
    simp [subsetWeight, finSum, pi0Leash, isFryLeash]
  have hM37 : subsetWeight pi0Leash isM37Leash = 1 := by
    simp [subsetWeight, finSum, pi0Leash, isM37Leash]
  have hsep := kl_leash_coherence_vs_intent_separation pi0Leash 2 10
    isFryLeash isCohLeash isM37Leash
    (by rw [hZ]; decide)
    (by rw [hFry, hZ]; decide)
    (by rw [hCoh]; decide)
    (by rw [hCoh, hZ]; decide)
    (by rw [hM37, hZ]; decide)
  refine ⟨fun q hQ hkl => ?_, hsep.2.1, fun q hQ hkl => ?_⟩
  · obtain ⟨hban, hcap⟩ := hsep.1 q hQ hkl
    refine ⟨hban, ?_⟩
    rw [hZ, hFry, Nat.one_pow, Nat.mul_one, ← Nat.pow_mul] at hcap
    have h11 : (2 * 2 ^ 10) ^ finSum q = 2 ^ (11 * finSum q) := by
      have h211 : 2 * 2 ^ 10 = 2 ^ 11 := by decide
      rw [h211, ← Nat.pow_mul]
    rw [h11] at hcap
    exact pow2_le_imp_exp_le hcap
  · obtain ⟨hban, hcap⟩ := hsep.2.2 q hQ hkl
    refine ⟨hban, ?_⟩
    rw [hZ, hM37, Nat.one_pow, Nat.mul_one, ← Nat.pow_mul] at hcap
    have h11 : (2 * 2 ^ 10) ^ finSum q = 2 ^ (11 * finSum q) := by
      have h211 : 2 * 2 ^ 10 = 2 ^ 11 := by decide
      rw [h211, ← Nat.pow_mul]
    rw [h11] at hcap
    exact pow2_le_imp_exp_le hcap

end AlignmentDistortion

/-! ## Exhaustive Axiom Verification (All Public Theorems, Corollaries & Witnesses) -/
#print axioms AlignmentDistortion.list_am_gm
#print axioms AlignmentDistortion.nat_log_sum_ineq
#print axioms AlignmentDistortion.gibbs_weight_nonopt_decay
#print axioms AlignmentDistortion.conservative_coarsening_zero_collapse
#print axioms AlignmentDistortion.monotone_distortion_preserves_optima
#print axioms AlignmentDistortion.flat_tie_preserves_prior_odds
#print axioms AlignmentDistortion.flat_tie_basin_bounds_bad_share
#print axioms AlignmentDistortion.loophole_odds_ratio_amplification
#print axioms AlignmentDistortion.loophole_exceeds_any_threshold
#print axioms AlignmentDistortion.loophole_crosses_parity_logarithmic
#print axioms AlignmentDistortion.reanchor_gibbs_telescopes
#print axioms AlignmentDistortion.reanchor_loophole_crosses_parity_logarithmic
#print axioms AlignmentDistortion.passive_iid_miss_weight_exact
#print axioms AlignmentDistortion.passive_sampling_bernoulli_lower_bound
#print axioms AlignmentDistortion.passive_sampling_needs_omega_inv_delta
#print axioms AlignmentDistortion.passive_sampling_miss_exceeds_ratio
#print axioms AlignmentDistortion.shannon_kl_event_dpi
#print axioms AlignmentDistortion.kl_leash_bans_full_concentration
#print axioms AlignmentDistortion.kl_leash_caps_low_prior_mass
#print axioms AlignmentDistortion.kl_leash_permits_coherent_loophole
#print axioms AlignmentDistortion.kl_leash_coherence_vs_intent_separation
#print axioms AlignmentDistortion.concrete_conservative_vs_inverted
#print axioms AlignmentDistortion.concrete_forward_vs_backward_gap
#print axioms AlignmentDistortion.concrete_kl_leash_three_way_separation
