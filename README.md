# BiNS-LoRA-Eval: Auditable Edge Continual Learning & Multi-Hop Verification Suite

[![Lean 4 Verification](https://github.com/aradhyasharma24-blip/BiNS-LoRA-Eval/actions/workflows/verify-lean.yml/badge.svg)](https://github.com/aradhyasharma24-blip/BiNS-LoRA-Eval/actions/workflows/verify-lean.yml)

Public, reproducible verification ledger for **AETHER** (**BiNS-LoRA** + **BLR-MoE v0.7**) on an 8 GiB Apple Silicon laptop (`Qwen2.5-Coder-3B-Instruct-MLX-4bit`, greedy decoding `temp=0.0`, `pure_weight_only=True`, zero serve-time context tokens).

---

## 1. Executive Summary

**AETHER** (`BiNS-LoRA` + `BLR-MoE v0.7`) is a memory-bounded continual weight-space learning and refractory multi-hop synthesis engine for 4-bit quantized LLMs running on consumer 8 GiB unified-memory Apple Silicon (`<= 2.50 GiB` offline adaptation target, `<= 2.00 GiB` interactive serving ceiling).

- **Beats the KV-Cache Memory Wall:** Full-context KV-cached RAG on 16,000–17,910 tokens consumes 567–639 MiB of KV cache alone, pushing peak Metal RAM to `2.69–2.73 GiB` (breaching the 2.50 GiB ceiling) with `> 120 s` prefill. AETHER compiles knowledge directly into low-rank adapters and disk-backed SSD experts (`0` serve-time context tokens, `1.88–1.9347 GiB` serve RAM).
- **Prevents Catastrophic Forgetting:** Orthogonal subspace protection against a pinned base-model anchor (`W_0`), transactional verify-before-commit gating, and capacity-triggered SSD expert spillover preserve general math and coding (`63.41%` vs. `26.22%` for `O-LoRA` on full HumanEval-164; `86.0%` on HumanEval-50 under live v0.5 stabilization; `84.0%` with `100.0%` router abstention under v0.6/v0.7).
- **Enables Cross-Expert Multi-Hop Synthesis (`BLR-MoE v0.7`):** Isolated-cue refractory chaining composes up to 4 disjoint frozen SSD experts without context concatenation, achieving **`75.0%` (`9/12`)** across 2-, 3-, and 4-hop queries (vs. `0/12` for `W_0`, Static Top-1, and Static Top-2) at **`1.9347 GiB`** peak BLR serving RAM.

---

## 2. Headline Results

All metrics below are independently recomputed from raw per-problem records in [`results/`](results/) by [`verify_results.py`](verify_results.py) with 95% Wilson confidence intervals.

### A. Cross-Track Headline Summary

| Benchmark / Track | System / Arm | Verified Score | Key Baseline / Gate | Serve RAM | Raw Ledger |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v0.7 BLR-MoE Multi-Hop (2–4H)** | **BLR-MoE v0.7** | **`9/12` (`75.0%`)** (`3/4` each 2H/3H/4H) | `0/12` (`W_0`, Static Top-1/Top-2); `16/16` 1-hop; `4/4` nonce abs. | **`1.9347 GiB`** | [`v07_multihop_blr_results.json`](results/v07_multihop_blr_results.json) |
| **v0.7 Safety & Code Retention** | `BASE_ANCHOR` / HumanEval-50 | `30/32` (`93.75%`) / **`42/50` (`84.0%`)** | `100.0%` abstention (`32/32` anchor, `50/50` HE-50; CI `[71.49, 91.66]`) | `2.0887 GiB` (HE) | [`v07_multihop_blr_results.json`](results/v07_multihop_blr_results.json) |
| **Full HumanEval-164 `pass@1`** | **`BiNS-LoRA` v5 (`T=5`, `seed=42`)** | **`104/164` (`63.41%`)** `[55.81, 70.40]` | **`+37.19 pp`** vs. `O-LoRA` `43/164` (`26.22%`); `W_0` `120/164` (`73.17%`) | `2.14 GB` | [`v02_full_humaneval_164_results.json`](results/v02_full_humaneval_164_results.json) |
| **GSM8K-50 & HumanEval-50** | `BiNS-LoRA` (`T=5` / Clustered) | `48.0%–56.0%` GSM8K / `82.0%–92.0%` HE-50 | `O-LoRA` `T=5`: `16/50` (`32.0%`) GSM8K, `19/50` (`38.0%`) HE-50 | `2.03–2.10 GB` | [`v02_standard_benchmarks_results.json`](results/v02_standard_benchmarks_results.json) |
| **v0.5 Live Continual (5-Story)** | Homeostatic Single-Expert | **`19/20` (`95.0%`)** OOD, `5/5` commits | **`43/50` (`86.0%`, `+0.00 pp` vs. `W_0`)** HE-50; `27/30` (`90.0%`) anchor | `2.083 GiB` (HE) | [`v05_model_mesh_live_results.json`](results/v05_model_mesh_live_results.json), [`v05_humaneval50_comparison.json`](results/v05_humaneval50_comparison.json) |
| **v0.6 Disk-Backed MoE (`T=15` Docs)** | Per-Doc Sub-Proto + Strict Gate | **`23/28` (`82.14%`)** OOD (`0.0%` `W_0` base) | `92.86%` Top-1 (`96.43%` Top-2) routing; `42/50` (`84.0%`, `100%` abs.) | **`1.8776 GiB`** | [`v06_moe_stress_results.json`](results/v06_moe_stress_results.json) |
| **17,910-Token Starlette/FastAPI** | Live `BiNS-LoRA` (`0` ctx tokens) | **`11/15` (`73.3%`)** (`1.96 s` / query) | Ties BM25 (`2.98 s`, `2.14 GB`); KV-RAG `2.73 GB` (`>2.50` breach, `4.68 s`) | **`1.89 GB`** | [`v02_real_16k_doc_results.json`](results/v02_real_16k_doc_results.json) |

### B. `T = 5` Retention vs. `O-LoRA` (3-Seed Single-Band & Clustered)

| Method / Regime | $D_1$ (/7) | Sealed Recall (/29) | Gen. Logic (/20) | Train / Serve RAM | Raw Ledger |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `O-LoRA` ($\lambda=0.5$, `T=5`, 3-seed) | `0.67 ± 0.58` | `11.67 ± 1.15` (`40.23%`) | `7.00 ± 1.00` | `2.37 / 1.81 GB` | [`v02_t5_multiseed_olora_vs_bins_results.json`](results/v02_t5_multiseed_olora_vs_bins_results.json) |
| **`BiNS-LoRA` v5 (`T=5`, 3-seed)** | **`1.67 ± 0.58`** | **`15.67 ± 2.52` (`54.02%`)** | **`8.00 ± 1.00`** | `2.48 / 1.86 GB` | [`v02_t5_multiseed_olora_vs_bins_results.json`](results/v02_t5_multiseed_olora_vs_bins_results.json) |
| `O-LoRA` ($\lambda=0.5$, `T=5` single-band) | `1/7` | `13/29` (`44.8%`) | `6/20` (`0/7` Math) | `2.37 / 1.81 GB` | [`v02_olora_t5_single_band_results.json`](results/v02_olora_t5_single_band_results.json) |
| `BiNS-LoRA` Eviction (`T=5` single-band) | `3/7` | `18/29` (`62.1%`) | `8/20` | `2.40 / 1.86 GB` | [`v02_bins_t5_eviction_results.json`](results/v02_bins_t5_eviction_results.json) |
| **`BiNS-LoRA` v5 (`T=5` single-band)** | **`4/7`** | **`20/29` (`69.0%`)** | `7/20` | `2.48 / 1.86 GB` | [`v02_bins_t5_v5_results.json`](results/v02_bins_t5_v5_results.json) |
| `Clustered O-LoRA` ($\lambda=0.5$, `T=5`, 2-dom) | `3/7` | `20/29` (`69.0%`) | `9/9/8` (`C1/C2/C3`) | `2.37 / 1.79 GB` | [`v02_t5_clustered_olora_results.json`](results/v02_t5_clustered_olora_results.json) |
| **`Clustered BiNS-LoRA` (`T=5`, 2-dom)** | **`6/7`** | **`23/29` (`79.3%`)** | **`10/10/11` (`C1/C2/C3`)** | `2.48 / 1.88 GB` | [`v02_bins_clustered_t5_v2_results.json`](results/v02_bins_clustered_t5_v2_results.json) |

### C. 4-Arm Reviewer Ablations (`T = 2`, `pure_weight_only=True`)

Raw ledger: [`results/v02_reviewer_ablations_results.json`](results/v02_reviewer_ablations_results.json).

| Ablation Arm | Sealed (/14) | Gen. Logic (/20) | Train / Serve RAM |
| :--- | :---: | :---: | :---: |
| **Soft BiNS-LoRA (Frequent Directions)** | `11/14` (`78.6%`) | **`9/20`** | `2.55 / 1.90 GB` |
| **Random Orthogonal Subspace** | `10/14` (`71.4%`) | `8/20` | `2.54 / 1.95 GB` |
| **Input-Only Null-Space** | `11/14` (`78.6%`) | `8/20` | `2.55 / 1.90 GB` |
| **Strict Bi-Orthogonal** | **`12/14` (`85.7%`)** | `7/20` | `2.55 / 1.90 GB` |

Additional supporting ledgers: [`v02_bins_lora_results.json`](results/v02_bins_lora_results.json) (`T=2` baseline comparison vs. [`v02_unified_baseline_results.json`](results/v02_unified_baseline_results.json)), [`v02_peer_baselines_multiseed_results.json`](results/v02_peer_baselines_multiseed_results.json) (`T=2` 3-seed baselines), [`v02_vs_real_rag_results.json`](results/v02_vs_real_rag_results.json) (KV-cache RAM scaling sweep), [`v02_ssr_contradiction_results.json`](results/v02_ssr_contradiction_results.json) (amendment handling), and [`v05_humaneval50_w0.json`](results/v05_humaneval50_w0.json).

---

## 3. Verification Instructions

Verify SHA-256 integrity for all 33 synced artifacts (`data/`, `docs/`, `figures/`, and `results/`) and independently recompute every headline table, exact count, and 95% Wilson CI (zero external dependencies):

```bash
# 1. Verify SHA-256 checksums locally (macOS / Linux)
shasum -a 256 -c SHA256SUMS.txt

# 2. Run the zero-dependency audit script (verifies checksums, coverage, counts, and 95% Wilson CIs)
python3 verify_results.py
```

### Formal Verification (Lean 4)

Standalone, Mathlib-free Lean 4 (`v4.37.1`) proofs in [`verification/lean/`](verification/lean/) compile with `lake build --wfail` (zero warnings, zero `sorry`s, zero `sorryAx`, standard Lean axioms only: `propext`, `Classical.choice`, `Quot.sound`):

- **[`AetherVerify/EveConstraints.lean`](verification/lean/AetherVerify/EveConstraints.lean)** — formal model of `ConstraintSet` (`checkAll`, `getMinimumMargin`, `projectAll`):
  - `checkAll_empty`, `getMinimumMargin_empty`, `projectAll_empty` (empty-set edge cases)
  - `checkAll_true_iff`, `checkAll_sign_consistent` (sign consistency between validation and minimum margin)
  - `projectAll_singleton_sound`, `projectAll_singleton_idempotent`, `projectAll_sound_of_nonInterfering` (projection soundness and idempotence)
- **[`AetherVerify/CompilerFSM.lean`](verification/lean/AetherVerify/CompilerFSM.lean)** — formal model of the atomic `IDLE -> STAGED -> VERIFIED / GATE_FAILED -> COMMITTED / ROLLED_BACK` transaction state machine:
  - `no_commit_from_idle`, `no_commit_from_staged`, `no_commit_from_gateFailed`
  - `commit_step_requires_verified`, `no_reach_committed_from_gateFailed`
  - `committed_from_idle_all_gates_passed` (every reachable `COMMITTED` state satisfies `eveOk ∧ cargOk ∧ baseAnchorOk ∧ oodOk`)
  - `committed_terminal`, `rolledBack_terminal`

Reproduce locally (prints `#print axioms` verification output):

```bash
cd verification/lean && lake build --wfail
```

---

## 4. Repository Map

| Path | Public Verification Contents (Included Here) |
| :--- | :--- |
| [`results/`](results/) | 20 verified benchmark JSON logs with per-problem outputs, timings, and Metal RAM telemetry (`v0.2` through `v0.7 BLR-MoE`). |
| [`data/`](data/) | Deterministic benchmark evaluation sets (`gsm8k_test50.json`, `humaneval_test50.json`, `humaneval_full164.json`, `v05_model_mesh_stories.json`, `post_cutoff_docs_manifest.json`). |
| [`figures/`](figures/) | Public publication figures (`fig1_kv_cache_cliff.pdf`, `fig2_logic_vs_recall.pdf`, `fig_architecture_conceptual.pdf`, `fig_general_and_scaling.pdf`, `fig_moe_and_multihop.pdf`, `fig_ram_and_latency.pdf`). |
| [`docs/`](docs/) | Public pre-agreement technical briefs ([`AETHER_Technical_Brief_Public.pdf`](docs/AETHER_Technical_Brief_Public.pdf), [`bins_lora_faculty_brief_public.pdf`](docs/bins_lora_faculty_brief_public.pdf)). |
| [`verify_results.py`](verify_results.py) | Zero-dependency Python 3 audit harness verifying checksums, manifest coverage, and all 8 summary tables. |
| [`SHA256SUMS.txt`](SHA256SUMS.txt) | SHA-256 checksum manifest covering every tracked file in `data/`, `docs/`, `figures/`, and `results/`. |

**Withheld in Private Core Repository:** Proprietary BiNS-LoRA training kernels, subspace projection formulations, internal layer mappings, hyperparameter optimization schedules, disk-backed routing internals, and the AETHER compilation pipeline are held in a private repository during active scaling to 14B–70B models. Full source code and checkpoints are available to collaborating faculty, labs, and compute-grant reviewers upon request (`s20aradhya@gmail.com`).
