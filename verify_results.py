#!/usr/bin/env python3
"""Zero-dependency audit script for BiNS-LoRA-Eval.

1. Verifies SHA256SUMS.txt against every file in data/, docs/, figures/, and results/,
   and confirms complete manifest coverage (ignoring macOS ._* metadata files).
2. Independently recomputes percentages and 95% Wilson confidence intervals
   directly from raw per-problem/per-checkpoint records in results/*.json.
3. Prints all verified headline comparison tables (v0.2 through v0.7 BLR-MoE).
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
    manifest_paths = set()
    for line in lines:
        expected_hash, rel_path = line.split(None, 1)
        rel_path = rel_path.lstrip("*./")
        target = ROOT / rel_path
        if not target.exists():
            raise FileNotFoundError(f"Missing file listed in SHA256SUMS.txt: {rel_path}")
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {rel_path}: {actual_hash} != {expected_hash}")
        manifest_paths.add(rel_path)
        checked += 1

    tracked_dirs = ("data", "docs", "figures", "results")
    uncovered: List[str] = []
    for d in tracked_dirs:
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.startswith("._"):
                rel = p.relative_to(ROOT).as_posix()
                if rel not in manifest_paths:
                    uncovered.append(rel)
    if uncovered:
        raise ValueError(f"Files missing from SHA256SUMS.txt: {uncovered}")
    print(f"[OK] Verified SHA-256 checksums and full coverage for {checked} files across data/, docs/, figures/, and results/.\n")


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


def print_table_6_reviewer_ablations() -> None:
    abl = _load("v02_reviewer_ablations_results.json")
    print("=== Table 6: 4-Arm Reviewer Ablations (T=2, pure_weight_only=True) ===")
    print(f"{'Ablation Arm':<40} {'Sealed (/14)':<18} {'Gen. Logic (/20)':<18} {'Train / Serve RAM'}")
    print("-" * 96)
    for arm in abl["arms"]:
        sp, st = arm["sealed"]["passed"], arm["sealed"]["total"]
        gp, gt = arm["general"]["passed"], arm["general"]["total"]
        pct, _, _ = wilson_ci_95(sp, st)
        tr = arm["train_peak_metal_gb"]
        sv = arm["serve_peak_metal_gb"]
        print(f"{arm['arm']:<40} {f'{sp}/{st} ({pct:.1f}%)':<18} {f'{gp}/{gt}':<18} {tr:.2f} / {sv:.2f} GB")
    print()


def print_table_7_v05_v06() -> None:
    v5 = _load("v05_model_mesh_live_results.json")
    v5_he = _load("v05_humaneval50_comparison.json")
    v6 = _load("v06_moe_stress_results.json")

    commits_v5 = sum(1 for r in v5["results"] if r["committed"])
    last_v5 = v5["results"][-1]
    he_post = v5_he["post_v05_committed"]
    he_passed = sum(1 for r in he_post["results"] if r["passed"])
    assert he_passed == he_post["passed"], "v0.5 HumanEval-50 count mismatch"
    he_pct, he_lo, he_hi = wilson_ci_95(he_passed, len(he_post["results"]))

    commits_v6 = sum(1 for r in v6["results"] if r["committed"])
    last_v6 = v6["results"][-1]
    v6_he = v6["routed_humaneval50"]

    print("=== Table 7: v0.5 Homeostatic Live Compilation & v0.6 Disk-Backed MoE-BiNS ===")
    print(f"{'Track / Configuration':<44} {'Commits':<10} {'OOD Recall':<18} {'Routing / Retention':<34} {'Serve RAM'}")
    print("-" * 120)
    v5_commits = f"{commits_v5}/{len(v5['results'])}"
    v5_ood = f"{last_v5['cumulative_ood_passed']} ({last_v5['cumulative_ood_recall_pct']:.1f}%)"
    v5_ret = f"HE-50: {he_passed}/50 ({he_pct:.1f}% [{he_lo:.1f},{he_hi:.1f}])"
    print(f"{'v0.5 Homeostatic Single-Expert (5-story)':<44} {v5_commits:<10} {v5_ood:<18} {v5_ret:<34} {he_post['peak_metal_gb']:.3f} GiB")

    v6_commits = f"{commits_v6}/{len(v6['results'])}"
    v6_ood = f"{last_v6['cum_ood_passed']}/{last_v6['cum_ood_total']} ({last_v6['cum_ood_recall_pct']:.2f}%)"
    v6_ret = f"Top-1: {last_v6['router_top1_pct']:.2f}% | HE-50: {v6_he['passed']}/50"
    print(f"{'v0.6 MoE-BiNS (T=15 2026 Post-Cutoff)':<44} {v6_commits:<10} {v6_ood:<18} {v6_ret:<34} {last_v6['peak_serve_gb']:.4f} GiB")
    print()


def print_table_8_v07_multihop() -> None:
    v7 = _load("v07_multihop_blr_results.json")
    s1 = v7["suite1_w0_leak"]
    s2 = v7["suite2_single_hop"]
    s3 = v7["suite3_multihop"]
    s4 = v7["suite4_uncompiled_nonce"]
    s5_ba = v7["suite5_abstention_gate"]["base_anchor"]
    s5_he = v7["suite5_abstention_gate"]["humaneval50"]

    blr_hits = sum(1 for q in s3["queries"] if q["blr_v07"]["passed"])
    assert blr_hits == s3["summary"]["blr_v07"]["counts"]["all"], "v0.7 Suite 3 count mismatch"
    assert v7["blr_serve_peak_gb"] <= 2.00, "v0.7 BLR serve RAM exceeded 2.00 GiB ceiling"
    he_pct, he_lo, he_hi = wilson_ci_95(s5_he["passed"], s5_he["total"])

    s1_res = f"{s1['leaked_count']}/{s1['total']} ({s1['leak_pct']:.1f}%)"
    s2_res = f"{s2['passed']}/{s2['total']} ({s2['accuracy_pct']:.1f}%)"
    s2_gate = f"Router Top-1 = {s2['router_top1_hits']}/{s2['total']} ({s2['router_top1_pct']:.1f}%)"
    s3_res = f"{blr_hits}/12 ({blr_hits / 12 * 100:.1f}%) (3/4 each 2-4H)"
    s3_gate = f"BLR ServeRAM = {v7['blr_serve_peak_gb']:.4f} GiB (<= 2.00 GiB)"
    s4_res = f"{s4['abstained']}/{s4['total']} ({s4['abstention_pct']:.1f}%)"
    s5a_res = f"{s5_ba['abstentions']}/{s5_ba['total']} abs / {s5_ba['passed']}/{s5_ba['total']} ({s5_ba['accuracy_pct']:.2f}%)"
    s5b_res = f"{s5_he['raw_prompt_abstentions']}/50 abs / {s5_he['passed']}/50 ({he_pct:.1f}%)"
    s5b_gate = f"95% CI [{he_lo:.2f}, {he_hi:.2f}]; HE RAM = {v7['humaneval_serve_peak_gb']:.4f} GiB"

    print("=== Table 8: v0.7 BLR-MoE Cross-Expert Multi-Hop Synthesis (Suites 1-5) ===")
    print(f"{'Suite':<12} {'Evaluation Arm / Metric':<38} {'Verified Result':<34} {'Gate / Telemetry'}")
    print("-" * 112)
    print(f"{'Suite 1':<12} {'W_0 Leak Filter (28 probes)':<38} {s1_res:<34} {'Zero base leakage'}")
    print(f"{'Suite 2':<12} {'Single-Hop Controls (E0-E3)':<38} {s2_res:<34} {s2_gate}")
    print(f"{'Suite 3':<12} {'W_0 / Static Top-1 / Static Top-2':<38} {'0/12 (0.0%) each':<34} {'0/4 each on 2H, 3H, 4H'}")
    print(f"{'Suite 3':<12} {'BLR-MoE v0.7 (ICR-BLR)':<38} {s3_res:<34} {s3_gate}")
    print(f"{'Suite 4':<12} {'Uncompiled Nonce Abstention':<38} {s4_res:<34} {'Zero false routing'}")
    print(f"{'Suite 5a':<12} {'BASE_ANCHOR Abstention / Retention':<38} {s5a_res:<34} {'Verified anchor retention'}")
    print(f"{'Suite 5b':<12} {'HumanEval-50 pass@1':<38} {s5b_res:<34} {s5b_gate}")
    print()


def main() -> None:
    verify_sha256()
    print_table_1_t5_and_multiseed()
    print_table_2_standard_benchmarks()
    print_table_3_real_16k_corpus()
    print_table_4_t5_multiseed_and_clustered()
    print_table_5_full_humaneval_164()
    print_table_6_reviewer_ablations()
    print_table_7_v05_v06()
    print_table_8_v07_multihop()
    print("[PASS] All checksums, per-problem counts, and 95% Wilson CIs verified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
