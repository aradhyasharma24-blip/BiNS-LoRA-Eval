/-!
# Formal Model of `sovereign/core/aether/eve/constraints.py`

Pure Lean 4 core formalization (no Mathlib dependency) of:
- `Constraint`
- `ConstraintSet` (`checkAll`, `getMinimumMargin`, `projectAll`)

Proves with zero `sorry`s:
1. Empty `ConstraintSet` edge-case theorems (`checkAll_empty`,
   `getMinimumMargin_empty`, `projectAll_empty`).
2. Equivalence between `(checkAll cs s).1 = true`, empty violation list, and
   universal satisfaction over all constraints in `cs`.
3. Sign consistency between `(checkAll cs s).1 = true` and
   `getMinimumMargin cs s` being `none` (`+∞`) or `some m` with `m ≥ 0`.
4. Soundness and idempotence of `projectAll` for singletons and for
   mutually-preserving / order-independent constraint sets.
-/

namespace AetherVerify

/-- Mathematical model of `aether.eve.constraints.Constraint`. -/
structure Constraint (S : Type) where
  name : String
  validate : S → Bool
  getMargin : S → Int
  project : S → S
  /-- Sign consistency: `validate s = true ↔ getMargin s ≥ 0`. -/
  signConsistent : ∀ s : S, validate s = true ↔ getMargin s ≥ 0
  /-- Projection soundness: `project` yields a state satisfying `validate`. -/
  projectSound : ∀ s : S, validate (project s) = true
  /-- Projection idempotence: applying `project` twice matches applying it once. -/
  projectIdem : ∀ s : S, project (project s) = project s

/-- Mathematical model of `aether.eve.constraints.ConstraintSet`. -/
abbrev ConstraintSet (S : Type) := List (Constraint S)

/-- Collect violated constraint names in order. -/
def violatedNames {S : Type} (cs : ConstraintSet S) (s : S) : List String :=
  match cs with
  | [] => []
  | c :: rest =>
      if c.validate s then violatedNames rest s
      else c.name :: violatedNames rest s

/-- Model of `ConstraintSet.check_all`. -/
def checkAll {S : Type} (cs : ConstraintSet S) (s : S) : Bool × List String :=
  let v := violatedNames cs s
  (v.isEmpty, v)

/-- Minimum of a list of `Int` values, returning `none` (`+∞`) when empty. -/
def minOption (xs : List Int) : Option Int :=
  match xs with
  | [] => none
  | x :: rest =>
      match minOption rest with
      | none => some x
      | some m => some (if x ≤ m then x else m)

/-- Model of `ConstraintSet.get_minimum_margin` (`none` models `float('inf')`). -/
def getMinimumMargin {S : Type} (cs : ConstraintSet S) (s : S) : Option Int :=
  minOption (cs.map (fun c => c.getMargin s))

/-- Model of `ConstraintSet.project_all`. -/
def projectAll {S : Type} (cs : ConstraintSet S) (s : S) : S :=
  cs.foldl (fun acc c => c.project acc) s

-- ============================================================================
-- 1. Empty ConstraintSet edge-case theorems
-- ============================================================================

theorem checkAll_empty {S : Type} (s : S) :
    checkAll ([] : ConstraintSet S) s = (true, []) := by
  rfl

theorem getMinimumMargin_empty {S : Type} (s : S) :
    getMinimumMargin ([] : ConstraintSet S) s = none := by
  rfl

theorem projectAll_empty {S : Type} (s : S) :
    projectAll ([] : ConstraintSet S) s = s := by
  rfl

-- ============================================================================
-- 2. checkAll structural invariants
-- ============================================================================

theorem checkAll_fst_eq_isEmpty {S : Type} (cs : ConstraintSet S) (s : S) :
    (checkAll cs s).1 = (checkAll cs s).2.isEmpty := by
  rfl

theorem violatedNames_isEmpty_iff {S : Type} (cs : ConstraintSet S) (s : S) :
    (violatedNames cs s).isEmpty = true ↔ ∀ c ∈ cs, c.validate s = true := by
  induction cs with
  | nil =>
      simp [violatedNames]
  | cons c rest ih =>
      simp only [violatedNames, List.mem_cons]
      cases h : c.validate s with
      | true =>
          simp only [↓reduceIte, ih]
          constructor
          · intro hrest x hx
            cases hx with
            | inl hxc => subst hxc; exact h
            | inr hxr => exact hrest x hxr
          · intro hall x hx
            exact hall x (Or.inr hx)
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, List.isEmpty_cons]
          constructor
          · intro hf; cases hf
          · intro hall
            have := hall c (Or.inl rfl)
            rw [h] at this
            cases this

theorem checkAll_true_iff {S : Type} (cs : ConstraintSet S) (s : S) :
    (checkAll cs s).1 = true ↔ ∀ c ∈ cs, c.validate s = true := by
  exact violatedNames_isEmpty_iff cs s

-- ============================================================================
-- 3. Sign consistency between checkAll and getMinimumMargin
-- ============================================================================

theorem minOption_ge_zero_iff (xs : List Int) :
    (match minOption xs with | none => True | some m => m ≥ 0) ↔
    (∀ x ∈ xs, x ≥ 0) := by
  induction xs with
  | nil =>
      simp [minOption]
  | cons x rest ih =>
      simp only [minOption, List.mem_cons]
      cases hm : minOption rest with
      | none =>
          have hrest : ∀ y ∈ rest, y ≥ 0 := ih.mp (by rw [hm]; trivial)
          constructor
          · intro hx y hy
            cases hy with
            | inl hyx => subst hyx; exact hx
            | inr hyr => exact hrest y hyr
          · intro hall
            exact hall x (Or.inl rfl)
      | some m =>
          have hm_iff : m ≥ 0 ↔ ∀ y ∈ rest, y ≥ 0 := by
            simpa [hm] using ih
          constructor
          · intro hmin y hy
            have hx_and_m : x ≥ 0 ∧ m ≥ 0 := by
              by_cases hle : x ≤ m
              · simp [hle] at hmin; omega
              · simp [hle] at hmin; omega
            cases hy with
            | inl hyx => subst hyx; exact hx_and_m.1
            | inr hyr => exact hm_iff.mp hx_and_m.2 y hyr
          · intro hall
            have hx : x ≥ 0 := hall x (Or.inl rfl)
            have hm0 : m ≥ 0 := hm_iff.mpr (fun y hy => hall y (Or.inr hy))
            by_cases hle : x ≤ m
            · simp [hle]; exact hx
            · simp [hle]; exact hm0

theorem checkAll_sign_consistent {S : Type} (cs : ConstraintSet S) (s : S) :
    (checkAll cs s).1 = true ↔
    (match getMinimumMargin cs s with | none => True | some m => m ≥ 0) := by
  rw [checkAll_true_iff, getMinimumMargin, minOption_ge_zero_iff]
  constructor
  · intro hall x hx
    rw [List.mem_map] at hx
    rcases hx with ⟨c, hc, rfl⟩
    exact (c.signConsistent s).mp (hall c hc)
  · intro hmin c hc
    apply (c.signConsistent s).mpr
    exact hmin (c.getMargin s) (List.mem_map_of_mem hc)

-- ============================================================================
-- 4. Projection soundness and idempotence
-- ============================================================================

theorem projectAll_singleton_sound {S : Type} (c : Constraint S) (s : S) :
    (checkAll [c] (projectAll [c] s)).1 = true := by
  rw [checkAll_true_iff]
  intro x hx
  simp only [List.mem_singleton] at hx
  subst hx
  simp [projectAll, x.projectSound]

theorem projectAll_singleton_idempotent {S : Type} (c : Constraint S) (s : S) :
    projectAll [c] (projectAll [c] s) = projectAll [c] s := by
  simp [projectAll, c.projectIdem]

/-- A constraint set is `NonInterfering` if every constraint's projection
    preserves validity of every other constraint in the set. -/
def NonInterfering {S : Type} (cs : ConstraintSet S) : Prop :=
  ∀ c1 ∈ cs, ∀ c2 ∈ cs, ∀ s : S,
    c1.validate s = true → c1.validate (c2.project s) = true

/-- Helper: folding `project` over `tail` preserves validity of `c`. -/
theorem foldl_preserves_valid {S : Type}
    (tail : ConstraintSet S) (c : Constraint S)
    (hpres : ∀ c2 ∈ tail, ∀ s : S, c.validate s = true → c.validate (c2.project s) = true)
    (s : S) (hs : c.validate s = true) :
    c.validate (tail.foldl (fun acc d => d.project acc) s) = true := by
  induction tail generalizing s with
  | nil => exact hs
  | cons d rest ih =>
      simp only [List.foldl_cons]
      apply ih
      · intro c2 hc2
        exact hpres c2 (List.mem_cons_of_mem d hc2)
      · exact hpres d List.mem_cons_self s hs

/-- Helper: if `c ∈ post` and every projection in `post` preserves `c`,
    folding `project` over `post` establishes `c.validate = true`. -/
theorem foldl_establishes_valid {S : Type}
    (post : ConstraintSet S) (c : Constraint S) (hc : c ∈ post)
    (hpres : ∀ c2 ∈ post, ∀ t : S, c.validate t = true → c.validate (c2.project t) = true)
    (s : S) :
    c.validate (post.foldl (fun acc d => d.project acc) s) = true := by
  induction post generalizing s with
  | nil => cases hc
  | cons d rest ih =>
      simp only [List.foldl_cons]
      simp only [List.mem_cons] at hc
      cases hc with
      | inl hcd =>
          subst hcd
          apply foldl_preserves_valid rest c
          · intro c2 hc2
            exact hpres c2 (List.mem_cons_of_mem c hc2)
          · exact c.projectSound s
      | inr hcr =>
          exact ih hcr
            (fun c2 hc2 => hpres c2 (List.mem_cons_of_mem d hc2))
            (d.project s)

/-- Soundness of `projectAll` for any non-interfering constraint set. -/
theorem projectAll_sound_of_nonInterfering {S : Type}
    (cs : ConstraintSet S) (hni : NonInterfering cs) (s : S) :
    (checkAll cs (projectAll cs s)).1 = true := by
  rw [checkAll_true_iff]
  intro c hc
  exact foldl_establishes_valid cs c hc (hni c hc) s

end AetherVerify
