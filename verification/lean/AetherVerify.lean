import AetherVerify.EveConstraints
import AetherVerify.CompilerFSM

-- Axiom audit checks (must show only standard Lean axioms: propext, Classical.choice, Quot.sound)
#print axioms AetherVerify.checkAll_empty
#print axioms AetherVerify.checkAll_true_iff
#print axioms AetherVerify.checkAll_sign_consistent
#print axioms AetherVerify.projectAll_singleton_sound
#print axioms AetherVerify.projectAll_singleton_idempotent
#print axioms AetherVerify.projectAll_sound_of_nonInterfering
#print axioms AetherVerify.commit_step_requires_verified
#print axioms AetherVerify.no_reach_committed_from_gateFailed
#print axioms AetherVerify.committed_from_idle_all_gates_passed
