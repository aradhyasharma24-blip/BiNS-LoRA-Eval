/-!
# Formal Model of `TransactionalCompiler` Atomic State Machine

Models `sovereign/core/aether/learning/transactional_compiler.py`:
`IDLE -> STAGED -> VERIFIED (all gates pass) / GATE_FAILED -> COMMITTED / ROLLED_BACK`

Proves with zero `sorry`s:
1. No single step can reach `COMMITTED` from `IDLE`, `STAGED`, or `GATE_FAILED`.
2. Any transition to `COMMITTED` requires all four verification gates
   (`eveOk`, `cargOk`, `baseAnchorOk`, `oodOk`) to hold.
3. For every reachable execution trace starting from `IDLE`, reaching `COMMITTED`
   implies all verification gates passed (no unverified or gate-failed transaction
   can ever become `COMMITTED`).
4. `COMMITTED` and `ROLLED_BACK` are terminal states.
-/

namespace AetherVerify

/-- Verification gate outcomes corresponding to EVE, CARG, BASE_ANCHOR, and OOD checks. -/
structure GateResults where
  eveOk : Bool
  cargOk : Bool
  baseAnchorOk : Bool
  oodOk : Bool
  deriving Repr, DecidableEq

/-- True iff every mandatory safety/retention gate passed. -/
def GateResults.allPassed (g : GateResults) : Bool :=
  g.eveOk && g.cargOk && g.baseAnchorOk && g.oodOk

theorem GateResults.allPassed_iff (g : GateResults) :
    g.allPassed = true ↔
      g.eveOk = true ∧ g.cargOk = true ∧ g.baseAnchorOk = true ∧ g.oodOk = true := by
  simp [GateResults.allPassed, Bool.and_eq_true, and_assoc]

/-- States of a single atomic compiler transaction. -/
inductive TxState where
  | idle
  | staged
  | verified (gates : GateResults) (h : gates.allPassed = true)
  | gateFailed (gates : GateResults) (h : gates.allPassed = false)
  | committed (gates : GateResults) (h : gates.allPassed = true)
  | rolledBack
  deriving Repr

/-- Allowed atomic state transitions. -/
inductive TxStep : TxState → TxState → Prop where
  | stage : TxStep .idle .staged
  | verifyPass (g : GateResults) (h : g.allPassed = true) :
      TxStep .staged (.verified g h)
  | verifyFail (g : GateResults) (h : g.allPassed = false) :
      TxStep .staged (.gateFailed g h)
  | commit (g : GateResults) (h : g.allPassed = true) :
      TxStep (.verified g h) (.committed g h)
  | rollbackStaged : TxStep .staged .rolledBack
  | rollbackVerified (g : GateResults) (h : g.allPassed = true) :
      TxStep (.verified g h) .rolledBack
  | rollbackFailed (g : GateResults) (h : g.allPassed = false) :
      TxStep (.gateFailed g h) .rolledBack

/-- Reflexive-transitive reachability relation for transaction traces. -/
inductive TxReach : TxState → TxState → Prop where
  | refl (s : TxState) : TxReach s s
  | step {s1 s2 s3 : TxState} : TxStep s1 s2 → TxReach s2 s3 → TxReach s1 s3

/-- Inductive safety invariant: any state in the `committed` constructor carries
    proof that all four verification gates passed. -/
def isSafeCommit (s : TxState) : Prop :=
  match s with
  | .committed g _ =>
      g.eveOk = true ∧ g.cargOk = true ∧ g.baseAnchorOk = true ∧ g.oodOk = true
  | _ => True

-- ============================================================================
-- Core Safety Theorems
-- ============================================================================

theorem no_commit_from_idle (g : GateResults) (h : g.allPassed = true) :
    ¬ TxStep .idle (.committed g h) := by
  intro hs; cases hs

theorem no_commit_from_staged (g : GateResults) (h : g.allPassed = true) :
    ¬ TxStep .staged (.committed g h) := by
  intro hs; cases hs

theorem no_commit_from_gateFailed
    (g1 g2 : GateResults) (h1 : g1.allPassed = false) (h2 : g2.allPassed = true) :
    ¬ TxStep (.gateFailed g1 h1) (.committed g2 h2) := by
  intro hs; cases hs

theorem commit_step_requires_verified {s : TxState} {g : GateResults}
    {h : g.allPassed = true} (ht : TxStep s (.committed g h)) :
    s = .verified g h ∧
      g.eveOk = true ∧ g.cargOk = true ∧ g.baseAnchorOk = true ∧ g.oodOk = true := by
  cases ht
  exact ⟨rfl, (GateResults.allPassed_iff g).mp h⟩

theorem committed_terminal {g : GateResults} {h : g.allPassed = true}
    {s' : TxState} : ¬ TxStep (.committed g h) s' := by
  intro hs; cases hs

theorem rolledBack_terminal {s' : TxState} : ¬ TxStep .rolledBack s' := by
  intro hs; cases hs

theorem no_reach_committed_from_gateFailed
    (g1 g2 : GateResults) (h1 : g1.allPassed = false) (h2 : g2.allPassed = true) :
    ¬ TxReach (.gateFailed g1 h1) (.committed g2 h2) := by
  intro hr
  cases hr with
  | step hs hr' =>
      cases hs with
      | rollbackFailed =>
          cases hr' with
          | step hs2 _ => cases hs2

theorem txReach_preserves_safeCommit {s1 s2 : TxState}
    (hr : TxReach s1 s2) : isSafeCommit s2 := by
  induction hr with
  | refl s =>
      cases s with
      | committed g h => exact (GateResults.allPassed_iff g).mp h
      | _ => trivial
  | step _ _ ih => exact ih

/-- End-to-end guarantee: any `committed` state reached from `idle` has
    `eveOk = cargOk = baseAnchorOk = oodOk = true`. -/
theorem committed_from_idle_all_gates_passed
    (g : GateResults) (h : g.allPassed = true)
    (hr : TxReach .idle (.committed g h)) :
    g.eveOk = true ∧ g.cargOk = true ∧ g.baseAnchorOk = true ∧ g.oodOk = true := by
  exact txReach_preserves_safeCommit hr

end AetherVerify
