/-
  ComplexLpSlicing.lean
  Pure Init-only Lean 4.36.0 formalization of the structural, algebraic,
  and domain-coverage theorems underlying:
    Sharp Dimension-Free Maximal Complex Hyperplane Sections of B_p^n(C)
    for all p in (2, infinity], all n >= 2, and all unit vectors a in S_C^{n-1}.

  Author: Lluis Eriksson
  Axioms: <= {propext, Quot.sound} (complete kernel-checked proofs).
-/

namespace ComplexLpSlicing

/-- Exact rational number represented as numerator / denominator with den > 0. -/
structure RatQ where
  num : Int
  den : Nat
  den_pos : 0 < den

namespace RatQ

def le (x y : RatQ) : Prop :=
  x.num * (y.den : Int) ≤ y.num * (x.den : Int)

def lt (x y : RatQ) : Prop :=
  x.num * (y.den : Int) < y.num * (x.den : Int)

def ofNat (n : Nat) : RatQ := ⟨(n : Int), 1, by omega⟩

def mkPos (n : Int) (d : Nat) (h : 0 < d) : RatQ := ⟨n, d, h⟩

theorem le_refl (x : RatQ) : le x x := by
  unfold le
  omega

theorem lt_imp_le {x y : RatQ} (h : lt x y) : le x y := by
  unfold lt le at *
  omega

theorem le_total (x y : RatQ) : le x y ∨ le y x := by
  unfold le
  omega

theorem le_or_gt (x y : RatQ) : le x y ∨ lt y x := by
  unfold le lt
  omega

/-- Cross-multiplication transitivity: if x <= y and y <= z then x <= z. -/
theorem le_trans {x y z : RatQ} (hxy : le x y) (hyz : le y z) : le x z := by
  unfold le at *
  have hxd : (0 : Int) < (x.den : Int) := by exact_mod_cast x.den_pos
  have hyd : (0 : Int) < (y.den : Int) := by exact_mod_cast y.den_pos
  have hzd : (0 : Int) < (z.den : Int) := by exact_mod_cast z.den_pos
  have h1 : x.num * (y.den : Int) * (z.den : Int) ≤ y.num * (x.den : Int) * (z.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hxy (Int.le_of_lt hzd)
  have h2 : y.num * (z.den : Int) * (x.den : Int) ≤ z.num * (y.den : Int) * (x.den : Int) :=
    Int.mul_le_mul_of_nonneg_right hyz (Int.le_of_lt hxd)
  have heq1 : y.num * (x.den : Int) * (z.den : Int) = y.num * (z.den : Int) * (x.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (x.den : Int) (z.den : Int), ← Int.mul_assoc]
  have heq2 : x.num * (y.den : Int) * (z.den : Int) = x.num * (z.den : Int) * (y.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (y.den : Int) (z.den : Int), ← Int.mul_assoc]
  have heq3 : z.num * (y.den : Int) * (x.den : Int) = z.num * (x.den : Int) * (y.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (y.den : Int) (x.den : Int), ← Int.mul_assoc]
  rw [heq2, heq1] at h1
  rw [heq3] at h2
  have h3 : x.num * (z.den : Int) * (y.den : Int) ≤ z.num * (x.den : Int) * (y.den : Int) :=
    Int.le_trans h1 h2
  exact Int.le_of_mul_le_mul_right h3 hyd

end RatQ

/-!
  SECTION 1: Case 1 / Case 2 Geometric-Analytic Dichotomy
  Given coordinate weights w_j = |a_j|^2 and a positive threshold tau = 1 / C_C(p),
  either some coordinate satisfies w_j >= tau (Case 1: orthogonal projection bound
  A_{n,p}(a) <= 1 / w_j <= C_C(p)), or EVERY coordinate satisfies w_j < tau
  (Case 2: Holder reduction with exponents s_j = 1 / w_j > C_C(p)).
-/

theorem case_dichotomy (tau : RatQ) :
    ∀ ws : List RatQ,
      (∃ w, w ∈ ws ∧ RatQ.le tau w) ∨ (∀ w, w ∈ ws → RatQ.lt w tau)
  | [] => Or.inr (fun _ h => nomatch h)
  | w :: rest =>
    match RatQ.le_or_gt tau w with
    | Or.inl hge => Or.inl ⟨w, List.Mem.head rest, hge⟩
    | Or.inr hlt =>
      match case_dichotomy tau rest with
      | Or.inl ⟨w', hmem, hge'⟩ => Or.inl ⟨w', List.Mem.tail w hmem, hge'⟩
      | Or.inr hall =>
        Or.inr fun u hu =>
          match hu with
          | List.Mem.head _ => hlt
          | List.Mem.tail _ htail => hall u htail

/-!
  SECTION 2: Exact Domain-Coverage Theorem (ZERO Gaps in (2, inf) x [1, inf))
  The 6 FLINT-Arb certificates partition {(p, s) : p > 2, s >= C_C(p) >= 1} into:
    - Region I-a:  p in (2, 2.003], s in [1, 1.40]
    - Region I-c:  p in (2, 2.03],  s in [1.40, 2]
    - Region I-b:  p in (2, 2.03],  s >= 2
    - Region IVb:  p in [2.003, 2.8], s in [1, 2]
    - Region II:   p >= 2.8,        s in [1, 2]
    - Region IVa:  p in [2.03, 10], s >= 2
    - Region III:  p >= 10,         s >= 2
  We formally prove that EVERY rational point (p, s) with p > 2 and s >= 1 lies
  in at least one certified subregion (zero gaps at every seam).
-/

def r1    : RatQ := RatQ.mkPos 1 1 (by omega)
def r140  : RatQ := RatQ.mkPos 140 100 (by omega)
def r2    : RatQ := RatQ.mkPos 2 1 (by omega)
def r2003 : RatQ := RatQ.mkPos 2003 1000 (by omega)
def r203  : RatQ := RatQ.mkPos 203 100 (by omega)
def r28   : RatQ := RatQ.mkPos 28 10 (by omega)
def r10   : RatQ := RatQ.mkPos 10 1 (by omega)

def inRegionIa  (p s : RatQ) : Prop := RatQ.lt r2 p ∧ RatQ.le p r2003 ∧ RatQ.le r1 s ∧ RatQ.le s r140
def inRegionIc  (p s : RatQ) : Prop := RatQ.lt r2 p ∧ RatQ.le p r203  ∧ RatQ.le r140 s ∧ RatQ.le s r2
def inRegionIb  (p s : RatQ) : Prop := RatQ.lt r2 p ∧ RatQ.le p r203  ∧ RatQ.le r2 s
def inRegionIVb (p s : RatQ) : Prop := RatQ.le r2003 p ∧ RatQ.le p r28 ∧ RatQ.le r1 s ∧ RatQ.le s r2
def inRegionII  (p s : RatQ) : Prop := RatQ.le r28 p ∧ RatQ.le r1 s ∧ RatQ.le s r2
def inRegionIVa (p s : RatQ) : Prop := RatQ.le r203 p ∧ RatQ.le p r10 ∧ RatQ.le r2 s
def inRegionIII (p s : RatQ) : Prop := RatQ.le r10 p ∧ RatQ.le r2 s

def inCertifiedDomain (p s : RatQ) : Prop :=
  inRegionIa p s ∨ inRegionIc p s ∨ inRegionIb p s ∨
  inRegionIVb p s ∨ inRegionII p s ∨ inRegionIVa p s ∨ inRegionIII p s

theorem domain_coverage_zero_gaps (p s : RatQ) (hp : RatQ.lt r2 p) (hs : RatQ.le r1 s) :
    inCertifiedDomain p s := by
  have h2003_le_203 : RatQ.le r2003 r203 := by
    show (2003 : Int) * ((100 : Nat) : Int) ≤ (203 : Int) * ((1000 : Nat) : Int)
    omega
  cases RatQ.le_total s r2 with
  | inl hs_le_2 =>
    cases RatQ.le_total p r2003 with
    | inl hp_le_2003 =>
      cases RatQ.le_total s r140 with
      | inl hs_le_140 =>
        exact Or.inl ⟨hp, hp_le_2003, hs, hs_le_140⟩
      | inr hs_ge_140 =>
        exact Or.inr (Or.inl ⟨hp, RatQ.le_trans hp_le_2003 h2003_le_203, hs_ge_140, hs_le_2⟩)
    | inr hp_ge_2003 =>
      cases RatQ.le_total p r28 with
      | inl hp_le_28 =>
        exact Or.inr (Or.inr (Or.inr (Or.inl ⟨hp_ge_2003, hp_le_28, hs, hs_le_2⟩)))
      | inr hp_ge_28 =>
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨hp_ge_28, hs, hs_le_2⟩))))
  | inr hs_ge_2 =>
    cases RatQ.le_total p r203 with
    | inl hp_le_203 =>
      exact Or.inr (Or.inr (Or.inl ⟨hp, hp_le_203, hs_ge_2⟩))
    | inr hp_ge_203 =>
      cases RatQ.le_total p r10 with
      | inl hp_le_10 =>
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨hp_ge_203, hp_le_10, hs_ge_2⟩)))))
      | inr hp_ge_10 =>
        exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨hp_ge_10, hs_ge_2⟩)))))

/-- Specialization to the theorem domain s >= C_C(p) > 1: for any threshold cc > 1,
    every rational point (p, s) with p > 2 and s >= cc lies in a certified subregion. -/
theorem domain_coverage_above_CC (p s cc : RatQ) (hp : RatQ.lt r2 p)
    (hcc : RatQ.lt r1 cc) (hs : RatQ.le cc s) : inCertifiedDomain p s :=
  domain_coverage_zero_gaps p s hp (RatQ.le_trans (RatQ.lt_imp_le hcc) hs)

/-!
  SECTION 3: Exact Mill's Ratio Derivative Identity
  For h(z) = ((2 z^2 + 2) / (z (2 z^2 + 3))) e^{-z^2} - sqrt(pi) erfc(z),
  the numerator of h'(z) * z^2 (2 z^2 + 3)^2 e^{z^2} is identically -6 < 0.
-/

private theorem mul_coeff_xy (a b x y : Int) : (a * x) * (b * y) = (a * b) * (x * y) := by
  rw [Int.mul_assoc, Int.mul_left_comm x b y, ← Int.mul_assoc]

private theorem mul_coeff_r (x b y : Int) : x * (b * y) = b * (x * y) := by
  rw [Int.mul_left_comm]

theorem mills_ratio_derivative_numerator (z : Int) :
    let u := z * z
    (4 * u * (2 * u + 3) - (2 * u + 2) * (6 * u + 3))
      - 2 * u * (2 * u + 2) * (2 * u + 3)
      + 2 * u * (2 * u + 3) * (2 * u + 3) = -6 := by
  intro u
  have e1 : 4 * u * (2 * u + 3) = 8 * (u * u) + 12 * u := by
    rw [Int.mul_add, mul_coeff_xy]
    have h4u3 : 4 * u * 3 = 12 * u := by rw [Int.mul_comm (4 * u) 3, ← Int.mul_assoc]; omega
    rw [h4u3]
    omega
  have e2 : (2 * u + 2) * (6 * u + 3) = 12 * (u * u) + 18 * u + 6 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, mul_coeff_xy]
    have h2u3 : 2 * u * 3 = 6 * u := by rw [Int.mul_comm (2 * u) 3, ← Int.mul_assoc]; omega
    have h26u : 2 * (6 * u) = 12 * u := by rw [← Int.mul_assoc]; omega
    rw [h2u3, h26u]
    omega
  have h2 : 2 * u * (2 * u + 3) * (2 * u + 3) - 2 * u * (2 * u + 2) * (2 * u + 3) =
            4 * (u * u) + 6 * u := by
    have hfac : 2 * u * (2 * u + 3) * (2 * u + 3) - 2 * u * (2 * u + 2) * (2 * u + 3) =
                2 * u * ((2 * u + 3) - (2 * u + 2)) * (2 * u + 3) := by
      have ha : 2 * u * (2 * u + 3) * (2 * u + 3) - 2 * u * (2 * u + 2) * (2 * u + 3) =
                (2 * u * (2 * u + 3) - 2 * u * (2 * u + 2)) * (2 * u + 3) := (Int.sub_mul _ _ _).symm
      rw [ha, ← Int.mul_sub]
    have hone : (2 * u + 3) - (2 * u + 2) = 1 := by omega
    rw [hfac, hone, Int.mul_one, Int.mul_add, mul_coeff_xy]
    have h2u3 : 2 * u * 3 = 6 * u := by rw [Int.mul_comm (2 * u) 3, ← Int.mul_assoc]; omega
    rw [h2u3]
    omega
  omega

/-- Equivalent algebraic identity showing 1 - 2c/(s+6c) = (s+4c)/(s+6c). -/
theorem mills_bound_identity (s c : Int) :
    (s + 6 * c) - 2 * c = s + 4 * c := by
  omega

/-!
  SECTION 4: Exact Sobolev-Holder Log-Convexity Numerator (Region II)
  d^2/ds^2 log H(p, s) = (2 - s)(2 s - 1) / (2 s^2 (s - 1)^2) >= 0 on s in (1, 2].
  For rational s = a / b with b > 0 and b < a <= 2 b, numerator (2b - a)(2a - b) >= 0.
-/

theorem sobolev_log_convexity_numerator (a b : Int) (hlo : b < a) (hhi : a ≤ 2 * b) :
    0 ≤ (2 * b - a) * (2 * a - b) := by
  have h1 : 0 ≤ 2 * b - a := by omega
  have h2 : 0 ≤ 2 * a - b := by omega
  exact Int.mul_nonneg h1 h2

theorem sobolev_log_convexity_strict (a b : Int) (hlo : b < a) (hhi : a < 2 * b) :
    0 < (2 * b - a) * (2 * a - b) := by
  have h1 : 0 < 2 * b - a := by omega
  have h2 : 0 < 2 * a - b := by omega
  exact Int.mul_pos h1 h2

/-!
  SECTION 5: Exact Monotonicity Series Identities (Theorem 2)
  (a) d/dalpha log C_C(2/alpha) = sum_{n>=1} (2/(n+2a) - 2/(n+a)) has numerator -2a < 0.
  (b) d/dalpha log kappa_{2/alpha} = sum_{n>=1} (4/(n+2a) - 3/(n+3a) - 1/(n+a))
      has numerator 2 n a > 0 for all n >= 1, a > 0.
-/

theorem C_C_monotonicity_term_numerator (n a : Int) :
    2 * (n + a) - 2 * (n + 2 * a) = -2 * a := by
  omega

theorem C_C_monotonicity_term_neg (n a : Int) (ha : 0 < a) :
    2 * (n + a) - 2 * (n + 2 * a) < 0 := by
  omega

theorem kappa_monotonicity_term_numerator (n a : Int) :
    4 * (n + a) * (n + 3 * a)
      - 3 * (n + a) * (n + 2 * a)
      - (n + 2 * a) * (n + 3 * a) = 2 * (n * a) := by
  have hcomm : a * n = n * a := Int.mul_comm a n
  have h1 : (n + a) * (n + 3 * a) = n * n + 4 * (n * a) + 3 * (a * a) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, mul_coeff_r n 3 a, mul_coeff_r a 3 a, hcomm]
    omega
  have h2 : (n + a) * (n + 2 * a) = n * n + 3 * (n * a) + 2 * (a * a) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, mul_coeff_r n 2 a, mul_coeff_r a 2 a, hcomm]
    omega
  have h3 : (n + 2 * a) * (n + 3 * a) = n * n + 5 * (n * a) + 6 * (a * a) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, mul_coeff_r, mul_coeff_xy]
    have h2an : 2 * a * n = 2 * (n * a) := by rw [Int.mul_assoc, hcomm]
    rw [h2an]
    omega
  have h4 : 4 * (n + a) * (n + 3 * a) = 4 * ((n + a) * (n + 3 * a)) := Int.mul_assoc 4 _ _
  have h5 : 3 * (n + a) * (n + 2 * a) = 3 * ((n + a) * (n + 2 * a)) := Int.mul_assoc 3 _ _
  rw [h4, h5, h1, h2, h3]
  omega

theorem kappa_monotonicity_term_pos (n a : Int) (hn : 0 < n) (ha : 0 < a) :
    0 < 4 * (n + a) * (n + 3 * a)
      - 3 * (n + a) * (n + 2 * a)
      - (n + 2 * a) * (n + 3 * a) := by
  rw [kappa_monotonicity_term_numerator]
  have hna : 0 < n * a := Int.mul_pos hn ha
  omega

/-!
  SECTION 6: Exact Sonine-Polya Bessel Energy Cancellation
  For u'' + w u = 0 with E = u^2 + (u')^2 / w, the numerator of w^2 E' satisfies
    2 w^2 u u' + 2 w u' (-w u) - (u')^2 w' = -(u')^2 w' <= 0 whenever w' >= 0.
-/

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases Int.le_total 0 x with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hn : 0 ≤ -x := by omega
    have heq : (-x) * (-x) = x * x := Int.neg_mul_neg x x
    rw [← heq]
    exact Int.mul_nonneg hn hn

theorem sonine_polya_energy_cancellation (u up w wp : Int) :
    2 * (w * w) * u * up + 2 * w * up * (-(w * u)) - (up * up) * wp = -((up * up) * wp) := by
  have hcancel : 2 * (w * w) * u * up + 2 * w * up * (-(w * u)) = 0 := by
    have h1 : 2 * w * up * (-(w * u)) = -(2 * w * up * (w * u)) := Int.mul_neg _ _
    have h2 : 2 * w * up * (w * u) = 2 * (w * w) * u * up := by
      simp only [Int.mul_assoc]
      have c1 : up * (w * u) = w * (u * up) := by
        rw [Int.mul_comm up (w * u), Int.mul_assoc, Int.mul_comm u up]
      rw [c1]
    rw [h1, h2]
    omega
  omega

theorem sonine_polya_energy_nonincreasing (u up w wp : Int) (hwp : 0 ≤ wp) :
    2 * (w * w) * u * up + 2 * w * up * (-(w * u)) - (up * up) * wp ≤ 0 := by
  rw [sonine_polya_energy_cancellation]
  have hsq : 0 ≤ up * up := int_sq_nonneg up
  have hprod : 0 ≤ (up * up) * wp := Int.mul_nonneg hsq hwp
  omega

/-!
  SECTION 7: Exact Quadratic Convexity Identity (s = 2 endpoint of R_s)
  R_2(a, d) = (a + d)^2 - a^2 - 2 a d = d^2 >= 0.
-/

theorem quadratic_convexity_remainder (a d : Int) :
    (a + d) * (a + d) - a * a - 2 * a * d = d * d := by
  simp only [Int.mul_add, Int.add_mul, Int.mul_assoc]
  have hcomm : d * a = a * d := Int.mul_comm d a
  omega

end ComplexLpSlicing

#print axioms ComplexLpSlicing.case_dichotomy
#print axioms ComplexLpSlicing.domain_coverage_zero_gaps
#print axioms ComplexLpSlicing.domain_coverage_above_CC
#print axioms ComplexLpSlicing.mills_ratio_derivative_numerator
#print axioms ComplexLpSlicing.sobolev_log_convexity_numerator
#print axioms ComplexLpSlicing.C_C_monotonicity_term_neg
#print axioms ComplexLpSlicing.kappa_monotonicity_term_pos
#print axioms ComplexLpSlicing.sonine_polya_energy_nonincreasing
#print axioms ComplexLpSlicing.quadratic_convexity_remainder
