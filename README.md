# BiNS-LoRA-Eval: Auditable Edge Continual Learning Benchmarks

Public, reproducible verification suite for **BiNS-LoRA** (Bi-Orthogonal Null-Space LoRA) on an 8 GB Apple Silicon laptop (`Qwen2.5-Coder-3B-Instruct-MLX-4bit`, greedy decoding `temp=0.0`, `pure_weight_only=True`, zero serve-time context tokens).

---

## 1. Problem Statement

Deploying specialized 4-bit quantized LLMs on consumer unified-memory edge hardware (8 GB M1 Air: `< 2.50 GB` Metal training ceiling, `< 2.00 GB` serving ceiling) faces two failure modes:

1. **KV-Cache Memory Wall in Long-Context RAG:** Prefilling 16,000–17,910 tokens on a 3B 4-bit model consumes 567–639 MB of KV cache alone, pushing peak Metal RAM to **2.69–2.73 GB** (breaching the 2.50 GB ceiling) with `> 120 s` prefill latency.
2. **Catastrophic Forgetting in Continual LoRA:** Naive sequential LoRA and unanchored orthogonal LoRA (`O-LoRA`) degrade prior domains and pre-trained reasoning as domains scale (`T = 5`).

---

## 2. High-Level System Architecture

BiNS-LoRA is a memory-bounded continual weight-adaptation framework:
- **Bi-Orthogonal Null-Space Projection:** Constrains low-rank adapter updates orthogonal to a pinned base-model anchor and prior domain activation subspaces maintained via streaming Frequent Directions sketching, without materializing dense weight matrices.
- **Memory-Bounded Micro-Batched Adaptation:** Answer-only chunked cross-entropy (`bs=1`) with adaptive convergence gating keeps Metal training RAM below the 2.50 GB edge ceiling.
- **Capacity-Triggered Cluster Spillover:** When a cluster's protected subspace reaches capacity, the frozen adapter (`3.19–6.38 MB`) is paged to disk and reset cleanly to the base anchor, with sub-millisecond inverted-index routing at serve time.

---

## 3. Verified Headline Results

### Table 1: Peer Baseline Comparison (`T = 2` 3-Seed & `T = 5` Single-Band)

| Method / Regime                                 | $D_1$ (/7)    | Sealed Recall            | Gen. Logic (/20)    | Train / Serve RAM |
| :---------------------------------------------- | :-----------: | :----------------------: | :-----------------: | :---------------: |
| **Soft `BiNS-LoRA` (`T=2`, 3-seed)**            | `4.33 ± 0.58` | **`11.33 ± 0.58` (/14)** | `7.67 ± 0.58`       | `2.55 / 1.90 GB`  |
| **Random Subspace (`T=2`, 3-seed)**             | `2.67 ± 2.31` | `9.67 ± 2.31` (/14)      | `9.00 ± 1.00`       | `2.56 / 1.90 GB`  |
| **`O-LoRA` ($\lambda=0.5$, `T=2`, 3-seed)**     | `5.00 ± 0.00` | `11.33 ± 0.58` (/14)     | `9.00 ± 1.00`       | `2.48 / 1.90 GB`  |
| **`O-LoRA` ($\lambda=0.5$, `T=5` single-band)** | `1/7`         | `13/29` (`44.8%`)        | `6/20` (`0/7` Math) | `2.37 / 1.81 GB`  |
| **`BiNS-LoRA` Eviction (`T=5` single-band)**    | `3/7`         | `18/29` (`62.1%`)        | `8/20`              | `2.40 / 1.86 GB`  |
| **`BiNS-LoRA` v5 (`T=5` single-band)**          | **`4/7`**     | **`20/29` (`69.0%`)**    | `7/20`              | `2.48 / 1.86 GB`  |

### Table 2: Standard General-Reasoning Benchmarks (`50` GSM8K + `50` HumanEval `pass@1`, 95% Wilson CI)

Evaluated independently on `openai/gsm8k` (`test[:50]`) and `openai/openai_humaneval` (`test[:50]`) with greedy decoding (`temp=0.0`, `max_tokens=256`, isolated 5 s subprocess execution).

| Model Arm                                       | GSM8K (/50, 95% Wilson CI)           | HumanEval `pass@1` (/50, 95% Wilson CI) | Serve Peak RAM |
| :---------------------------------------------- | :----------------------------------: | :-------------------------------------: | :------------: |
| **`W_0` Base** (`Qwen2.5-Coder-3B-4bit`)        | `20/50` (`40.0%` `[27.6, 53.8]`)     | `43/50` (`86.0%` `[73.8, 93.1]`)        | `2.00 GB`      |
| **Standard Unified LoRA (`T=2`)**               | `30/50` (`60.0%` `[46.2, 72.4]`)     | `44/50` (`88.0%` `[76.2, 94.4]`)        | `2.13 GB`      |
| **`O-LoRA` ($\lambda=0.5$, `T=5` single-band)** | `16/50` (`32.0%` `[20.8, 45.8]`)     | `19/50` (`38.0%` `[25.9, 51.9]`)        | `2.05 GB`      |
| **`BiNS-LoRA` (`T=5` single-band v5)**          | **`24/50` (`48.0%` `[34.8, 61.5]`)** | **`41/50` (`82.0%` `[69.2, 90.2]`)**    | `2.10 GB`      |
| **`BiNS-LoRA Clustered` (`Cluster 1: D1+D2`)**  | `28/50` (`56.0%` `[42.3, 68.8]`)     | `37/50` (`74.0%` `[60.5, 84.1]`)        | `2.03 GB`      |
| **`BiNS-LoRA Clustered` (`Cluster 2: D3+D4`)**  | `26/50` (`52.0%` `[38.5, 65.2]`)     | `46/50` (`92.0%` `[81.2, 96.9]`)        | `2.03 GB`      |

### Table 3: Live-Compiled 17,910-Token Real Starlette/FastAPI Corpus (`15` Unseen Probes)

| System                     | Score                 | Mean Query Latency | Context Tokens | Serve Peak RAM                 |
| :------------------------- | :-------------------: | :----------------: | :------------: | :----------------------------: |
| **`W_0` Base**             | `6/15` (`40.0%`)      | `1.39 s`           | `0`            | `1.78 GB`                      |
| **KV-Cached RAG**          | `13/15` (`86.7%`)     | `4.68 s`           | `17,958`       | `2.73 GB` (`> 2.50 GB` breach) |
| **BM25 Chunk RAG (top-2)** | `11/15` (`73.3%`)     | `2.98 s`           | `437`          | `2.14 GB`                      |
| **Live `BiNS-LoRA`**       | **`11/15` (`73.3%`)** | **`1.96 s`**       | **`0`**        | **`1.89 GB`**                  |

### Table 4: 3-Seed `T = 5` Single-Band & 2-Domain Clustered Peer Comparison (`seeds=[42, 137, 2026]`)

| Method / Regime                                      | $D_1$ (/7)        | Sealed Recall (/29)                  | Gen. Logic (/20)            | Train / Serve RAM |
| :--------------------------------------------------- | :---------------: | :----------------------------------: | :-------------------------: | :---------------: |
| **`O-LoRA` ($\lambda=0.5$, `T=5`, 3-seed)**          | `0.67 ± 0.58`     | `11.67 ± 1.15` (`40.23 ± 3.98%`)     | `7.00 ± 1.00`               | `2.37 / 1.81 GB`  |
| **`BiNS-LoRA` v5 (`T=5`, 3-seed)**                   | **`1.67 ± 0.58`** | **`15.67 ± 2.52` (`54.02 ± 8.68%`)** | **`8.00 ± 1.00`**           | `2.48 / 1.86 GB`  |
| **`Clustered O-LoRA` ($\lambda=0.5$, `T=5`, 2-dom)** | `3/7`             | `20/29` (`69.0%`)                    | `9/9/8` (`C1/C2/C3`)        | `2.37 / 1.79 GB`  |
| **`Clustered BiNS-LoRA` (`T=5`, 2-dom)**             | **`6/7`**         | **`23/29` (`79.3%`)**                | **`10/10/11` (`C1/C2/C3`)** | `2.48 / 1.88 GB`  |

### Table 5: Full 164/164 HumanEval `pass@1` (`seed=42` `T = 5` Checkpoints, 95% Wilson CI)

| Model Arm                                       | Passed (/164) | `pass@1` (95% Wilson CI)                    | Serve Peak RAM | Eval Time |
| :---------------------------------------------- | :-----------: | :-----------------------------------------: | :------------: | :-------: |
| **`W_0` Base** (`Qwen2.5-Coder-3B-4bit`)        | `120/164`     | `73.17%` `[65.92, 79.36]`                   | `2.11 GB`      | `909.6 s` |
| **`O-LoRA` ($\lambda=0.5$, `T=5` single-band)** | `43/164`      | `26.22%` `[20.09, 33.44]`                   | `2.14 GB`      | `557.8 s` |
| **`BiNS-LoRA` v5 (`T=5` single-band)**          | **`104/164`** | **`63.41%` `[55.81, 70.40]`** (`+37.19 pp`) | `2.14 GB`      | `793.6 s` |

### Table 6: v0.5 Single-Expert Stabilization & v0.6 Disk-Backed MoE-BiNS (`T = 15` Real 2026 Post-Cutoff Corpus)

| Configuration                                               | Sealed OOD Recall      | Routing / Retention                                                             | Serve Peak RAM   |
| :---------------------------------------------------------- | :--------------------: | :-----------------------------------------------------------------------------: | :--------------: |
| **v0.5 Single-Expert (`EN-FD + SLRD-BRA + CARG`, 5-story)** | **`19/20` (`95.0%`)**  | **`43/50` (`86.0%`, `+0.00 pp`)** HumanEval-50; `27/30` (`90.0%`) `BASE_ANCHOR` | `2.083 GiB` eval |
| **v0.6 MoE-BiNS (`--n-max 5`, blurred, `ood=0.50`)**        | `18/47` (`38.30%`)     | `Top-1 = 70.21%`, `Top-2 = 78.72%`, `42/50` HumanEval (`100%` abs)              | `1.899 GiB`      |
| **v0.6 MoE-BiNS (`--n-max 2`, per-doc proto, `ood=0.50`)**  | `18/39` (`46.15%`)     | `Top-1 = 82.05%`, `Top-2 = 87.18%`, `42/50` HumanEval (`100%` abs)              | `1.879 GiB`      |
| **v0.6 MoE-BiNS (`--n-max 2`, `ood=0.75`, `steps=72`)**     | **`23/28` (`82.14%`)** | **`Top-1 = 92.86%`**, **`Top-2 = 96.43%`**, **`42/50` HumanEval (`100%` abs)**  | **`1.878 GiB`**  |

### Table 7: v0.7 BLR-MoE Cross-Expert Multi-Hop Synthesis (`n_max=1`, `h_max=4`, `Qwen2.5-Coder-3B-Instruct-MLX-4bit`)

Evaluated under strict transactional gates (`ood_threshold=1.0`, `CARG`, `anchor_risk <= 1.0`, `drift_threshold=0.35`, `ServeRAM <= 2.00 GiB`; peak TrainRAM `2.6318–2.6511 GiB` across `E0–E3`; raw ledger: [`results/v07_multihop_blr_results.json`](results/v07_multihop_blr_results.json)).

| Suite        | Evaluation Arm / Metric              | Verified Result                                 | Gate / Telemetry                                  |
| :----------- | :----------------------------------- | :---------------------------------------------: | :-----------------------------------------------: |
| **Suite 1**  | `W_0` Leak Filter (`28` probes)      | **`0/28` (`0.0%`)**                             | Zero base leakage                                 |
| **Suite 2**  | Single-Hop Controls (`E0–E3`)        | **`16/16` (`100.0%`)**                          | `Router Top-1 = 16/16` (`100.0%`)                 |
| **Suite 3**  | `W_0` / Static Top-1 / Static Top-2  | `0/12` (`0.0%`) each                            | `0/4` on 2H, 3H, 4H                               |
| **Suite 3**  | **BLR-MoE v0.7 (`ICR-BLR`)**         | **`9/12` (`75.0%`)** (`3/4` each 2H/3H/4H)      | **`BLR ServeRAM = 1.9347 GiB`** (`<= 2.00 GiB`)   |
| **Suite 4**  | Uncompiled Nonce Abstention          | **`4/4` (`100.0%`)**                            | Zero false routing                                |
| **Suite 5a** | `BASE_ANCHOR` Abstention / Retention | `32/32` (`100.0%` abs.) / `30/32` (`93.75%`)    | `CARG`, `anchor_risk <= 1.0`, `drift=0.35`        |
| **Suite 5b** | HumanEval-50 `pass@1`                | `50/50` (`100.0%` abs.) / **`42/50` (`84.0%`)** | 95% CI `[71.49, 91.66]`; HE ServeRAM `2.0887 GiB` |

**Per-Chain Suite 3 Breakdown (`trace=[0, 1, 2, 3]` on all 12 queries) & Failure Mode (`C1 / Mirek-218`):**
- `C0` (`Velora-719`): **3/3** (`Oakhaven-82`, `Nyx-305`, `Cobalt-991`); `C2` (`Brindle-532`): **3/3** (`Galleon-76`, `Quarry-614`, `Saffron-378`); `C3` (`Zephyr-841`): **3/3** (`Linden-58`, `Orchid-923`, `Topaz-662`).
- `C1` (`Mirek-218`): **0/3** — `E0` achieves `100%` single-hop recall in isolation (`Suite 2 = 16/16`, `Solace-63`) and routing traverses `[0, 1, 2, 3]`, but under multi-hop framing the 4-bit 3B adapter emits `Kestrel-63` at hop 0 (blending `C0`'s `Kestrel` prefix with `C1`'s `-63` suffix instead of `Solace-63`), cascading to `Oakhaven-91` (2H vs. `Tarnish-91`), `Nyx-305` (3H vs. `Vesper-407`), and `Cobalt-991` (4H vs. `Amber-854`).

---

## 4. Quick Audit & Reproducibility

Verify all SHA-256 checksums, recompute every percentage and 95% Wilson CI from raw per-problem records, and inspect the headline tables (2 seconds, zero dependencies):

```bash
python3 verify_results.py
```

To reproduce the v0.7 BLR-MoE multi-hop benchmark (Suites 1–5 + HumanEval-50) from the private AETHER repository on Apple Silicon (`Qwen2.5-Coder-3B-Instruct-MLX-4bit`):

```bash
poc/.venv/bin/python -u benchmarks/bench_v07_multihop_blr.py --reuse-experts --n-max 1
```

Repository layout:
- `results/` — Verified raw JSON outputs including per-problem transcripts, timings, and Metal RAM telemetry.
- `data/` — Cached deterministic benchmark datasets (`gsm8k_test50.json`, `humaneval_test50.json`, `humaneval_full164.json`).
- `figures/` — Publication plots (`fig1_kv_cache_cliff.pdf`, `fig2_logic_vs_recall.pdf`).
- `verify_results.py` — Zero-dependency Python 3 audit script.
- `SHA256SUMS.txt` — SHA-256 checksums for all files in `results/` and `data/`.

---

## 5. Code & Collaboration Access

Core BiNS-LoRA training kernel and AETHER compiler are held in a private repository during active scaling to 14B–70B models. Full source code, checkpoints, and technical manuscript are available to collaborating faculty, labs, and compute-grant reviewers upon request (`s20aradhya@gmail.com`).
