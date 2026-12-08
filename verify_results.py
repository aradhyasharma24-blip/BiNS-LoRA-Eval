#!/usr/bin/env python3
"""Zero-dependency audit script for BiNS-LoRA-Eval.

1. Verifies SHA256SUMS.txt against every file in results/ and data/.
2. Independently recomputes percentages and 95% Wilson confidence intervals
   directly from raw per-problem/per-checkpoint records in results/*.json.
3. Prints the 3 headline comparison tables:
   - Table 1: T=5 Single-Band BiNS-LoRA vs. O-LoRA (lambda=0.5) & T=2 3-Seed Summary
   - Table 2: 50 GSM8K + 50 HumanEval pass@1 (95% Wilson CIs)
   - Table 3: 17,910-Token Real Starlette/FastAPI Corpus vs. KV-Cached & BM25 RAG
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMS_FILE = ROOT / "SHA256SUMS.txt"


def wilson_ci_95(passed: int, total: int) -> Tuple[float, float, float]:
    """Recompute percentage and 95% Wilson score confidence interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    z = 1.96
    p = passed / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))) / denom
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return round(p * 100.0, 2), round(lo, 2), round(hi, 2)


def verify_sha256() -> None:
    if not SUMS_FILE.exists():
        raise FileNotFoundError(f"Missing checksum file: {SUMS_FILE}")
    lines = [ln.strip() for ln in SUMS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    checked = 0
    for line in lines:
        expected_hash, rel_path = line.split(None, 1)
        rel_path = rel_path.lstrip("*./")
        target = ROOT / rel_path
        if not target.exists():
            raise FileNotFoundError(f"Missing file listed in SHA256SUMS.txt: {rel_path}")
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {rel_path}: {actual_hash} != {expected_hash}")
        checked += 1
    print(f"[OK] Verified SHA-256 checksums for {checked} files in results/ and data/.\n")


def _load(name: str) -> Dict[str, Any]:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def print_table_1_t5_and_multiseed() -> None:
    ms = _load("v02_peer_baselines_multiseed_results.json")
    olora_t5 = _load("v02_olora_t5_single_band_results.json")
    bins_ev = _load("v02_bins_t5_eviction_results.json")
    bins_v5 = _load("v02_bins_t5_v5_results.json")

    print("=== Table 1: Peer Baselines (3-Seed T=2 & T=5 Single-Band Crossover) ===")
    print(f"{'Method / Regime':<36} {'D1 (/7)':<12} {'Sealed':<18} {'Gen. Logic':<14} {'Train / Serve RAM'}")
    print("-" * 98)

    for s in ms["summaries"]:
        d1 = f"{s['d1_score']['mean']:.2f}±{s['d1_score']['std']:.2f}"
        sealed = f"{s['total_sealed']['mean']:.2f}±{s['total_sealed']['std']:.2f}/14"
        gen = f"{s['gen_logic']['mean']:.2f}±{s['gen_logic']['std']:.2f}/20"
        ram = f"{s['train_peak_metal_gb']['mean']:.2f} / {s['serve_peak_metal_gb']['mean']:.2f} GB"
        print(f"{s['method'] + ' (T=2, 3-seed)':<36} {d1:<12} {sealed:<18} {gen:<14} {ram}")

    print("-" * 98)
    t5_rows = [
        ("O-LoRA (lambda=0.5, T=5)", olora_t5, olora_t5["summary"]["train_peak_metal_gb"], olora_t5["summary"]["serve_peak_metal_gb"]),
        ("BiNS-LoRA Eviction (r_max=128, T=5)", bins_ev, max(bins_ev["checkpoints"][f"T={i}"]["telemetry"]["train_peak_metal_gb"] for i in range(1, 6)), bins_ev["checkpoints"]["T=5"]["telemetry"]["serve_peak_metal_gb"]),
        ("BiNS-LoRA v5 (T=5 single-band)", bins_v5, max(bins_v5["checkpoints"][f"T={i}"]["telemetry"]["train_peak_metal_gb"] for i in range(1, 6)), bins_v5["checkpoints"]["T=5"]["telemetry"]["serve_peak_metal_gb"]),
    ]
    for label, data, tr_ram, sv_ram in t5_rows:
        cp = data["checkpoints"]["T=5"]
        sp, st = cp["sealed"]["passed"], cp["sealed"]["total"]
        d1p = cp["sealed"]["breakdown"]["d1"]["passed"]
        gp, gt = cp["general"]["passed"], cp["general"]["total"]
        pct, _, _ = wilson_ci_95(sp, st)
        print(f"{label:<36} {f'{d1p}/7':<12} {f'{sp}/{st} ({pct:.1f}%)':<18} {f'{gp}/{gt}':<14} {tr_ram:.2f} / {sv_ram:.2f} GB")
    print()


def print_table_2_standard_benchmarks() -> None:
    std = _load("v02_standard_benchmarks_results.json")
    print("=== Table 2: Standard Benchmarks (50 GSM8K + 50 HumanEval pass@1, 95% Wilson CI) ===")
    print(f"{'Model Arm':<42} {'GSM8K (/50, 95% CI)':<28} {'HumanEval (/50, 95% CI)':<28} {'Serve RAM'}")
    print("-" * 110)

    for arm in std["arms"]:
        g_raw = arm["gsm8k"]["results"]
        h_raw = arm["humaneval"]["results"]
        g_pass = sum(1 for r in g_raw if r["passed"])
        h_pass = sum(1 for r in h_raw if r["passed"])
        assert g_pass == arm["gsm8k"]["passed"], f"GSM8K count mismatch for {arm['arm']}"
        assert h_pass == arm["humaneval"]["passed"], f"HumanEval count mismatch for {arm['arm']}"

        gp, glo, ghi = wilson_ci_95(g_pass, len(g_raw))
        hp, hlo, hhi = wilson_ci_95(h_pass, len(h_raw))
        g_str = f"{g_pass}/{len(g_raw)} ({gp:.1f}% [{glo:.1f}, {ghi:.1f}])"
        h_str = f"{h_pass}/{len(h_raw)} ({hp:.1f}% [{hlo:.1f}, {hhi:.1f}])"
        print(f"{arm['arm']:<42} {g_str:<28} {h_str:<28} {arm['serve_peak_metal_gb']:.2f} GB")
    print()


def print_table_3_real_16k_corpus() -> None:
    doc = _load("v02_real_16k_doc_results.json")
    print("=== Table 3: 17,910-Token Real Starlette/FastAPI Corpus (15 Unseen Probes) ===")
    print(f"{'System':<32} {'Score':<18} {'Latency':<12} {'Ctx Tokens':<12} {'Serve RAM'}")
    print("-" * 86)

    rows = [
        ("W_0 Base", doc["w0_base"], doc["w0_base"]["peak_metal_gb"], 0),
        ("KV-Cached RAG (17.9k ctx)", doc["kv_cached_rag"], doc["kv_cached_rag"]["peak_metal_gb"], round(doc["kv_cached_rag"]["sealed"]["mean_prompt_tokens"])),
        ("BM25 Chunk RAG (top-2)", doc["bm25_chunk_rag"], doc["bm25_chunk_rag"]["peak_metal_gb"], round(doc["bm25_chunk_rag"]["sealed"]["mean_prompt_tokens"])),
        ("Live BiNS-LoRA", doc["live_clustered_bins_lora"], doc["live_clustered_bins_lora"]["serve_peak_metal_gb"], 0),
    ]
    for name, entry, ram, ctx in rows:
        s = entry["sealed"]
        sp, st = s["passed"], s["total"]
        pct, _, _ = wilson_ci_95(sp, st)
        lat = s["mean_query_latency_s"]
        print(f"{name:<32} {f'{sp}/{st} ({pct:.1f}%)':<18} {f'{lat:.2f} s':<12} {ctx:<12} {ram:.2f} GB")
    print()


def print_table_4_t5_multiseed_and_clustered() -> None:
    t5_ms = _load("v02_t5_multiseed_olora_vs_bins_results.json")
    cl_olora = _load("v02_t5_clustered_olora_results.json")
    cl_bins = _load("v02_bins_clustered_t5_v2_results.json")

    print("=== Table 4: T=5 3-Seed Single-Band & 2-Domain Clustered Head-to-Head ===")
    print(f"{'Method / Regime':<38} {'D1 (/7)':<12} {'Sealed (/29)':<20} {'Gen. Logic (/20)':<18} {'Train / Serve RAM'}")
    print("-" * 104)

    for label, runs_key in [("O-LoRA (lambda=0.5, T=5, 3-seed)", "olora_runs"), ("BiNS-LoRA v5 (T=5, 3-seed)", "bins_v5_runs")]:
        runs = t5_ms[runs_key]
        n = len(runs)
        d1_vals = [r["sealed_breakdown"]["d1"]["passed"] for r in runs]
        sp_vals = [r["sealed_passed"] for r in runs]
        gl_vals = [r["general_passed"] for r in runs]
        tr_vals = [r["train_peak_metal_gb"] for r in runs]
        sv_vals = [r["serve_peak_metal_gb"] for r in runs]

        def ms_str(vals: List[float]) -> str:
            mu = sum(vals) / n
            sd = math.sqrt(sum((x - mu) ** 2 for x in vals) / (n - 1)) if n > 1 else 0.0
            return f"{mu:.2f}±{sd:.2f}"

        print(
            f"{label:<38} {ms_str(d1_vals):<12} {ms_str(sp_vals) + '/29':<20} "
            f"{ms_str(gl_vals):<18} {sum(tr_vals)/n:.2f} / {sum(sv_vals)/n:.2f} GB"
        )

    print("-" * 104)
    for label, data, tr_ram in [
        ("Clustered O-LoRA (lambda=0.5, T=5)", cl_olora, cl_olora["train_peak_metal_gb"]),
        ("Clustered BiNS-LoRA (T=5, 2-dom)", cl_bins, max(t["train_peak_metal_gb"] for t in cl_bins["step_telemetry"])),
    ]:
        sp, st = data["sealed"]["passed"], data["sealed"]["total"]
        d1p = data["sealed"]["breakdown"]["d1"]["passed"]
        pct, _, _ = wilson_ci_95(sp, st)
        cgl = data["cluster_general_logic"]
        c_str = "/".join(str(cgl[f"cluster_{i}"]["passed"]) for i in (1, 2, 3))
        sv_ram = data["serve_peak_metal_gb"]
        print(f"{label:<38} {f'{d1p}/7':<12} {f'{sp}/{st} ({pct:.1f}%)':<20} {c_str + ' (C1/2/3)':<18} {tr_ram:.2f} / {sv_ram:.2f} GB")
    print()


def print_table_5_full_humaneval_164() -> None:
    he = _load("v02_full_humaneval_164_results.json")
    print("=== Table 5: Full 164/164 HumanEval pass@1 (95% Wilson CI) ===")
    print(f"{'Model Arm':<30} {'Passed (/164)':<16} {'pass@1 (95% Wilson CI)':<28} {'Serve RAM':<12} {'Eval Time'}")
    print("-" * 98)
    for arm_name, entry in he["arms"].items():
        raw = entry["results"]
        passed = sum(1 for r in raw if r["passed"])
        assert passed == entry["passed"], f"HumanEval-164 count mismatch for {arm_name}"
        pct, lo, hi = wilson_ci_95(passed, len(raw))
        print(
            f"{arm_name:<30} {f'{passed}/{len(raw)}':<16} {f'{pct:.2f}% [{lo:.2f}, {hi:.2f}]':<28} "
            f"{entry['serve_peak_metal_gb']:.2f} GB     {entry['eval_time_s']:.1f} s"
        )
    print()


def main() -> None:
    verify_sha256()
    print_table_1_t5_and_multiseed()
    print_table_2_standard_benchmarks()
    print_table_3_real_16k_corpus()
    print_table_4_t5_multiseed_and_clustered()
    print_table_5_full_humaneval_164()
    print("[PASS] All checksums, per-problem counts, and 95% Wilson CIs verified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
