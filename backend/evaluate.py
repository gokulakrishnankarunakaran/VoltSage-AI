"""Evaluation Harness: Baseline (Vector-Only) vs Improved (Hybrid BM25+Vector + Cross-Encoder Rerank)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from backend.ingest import BASE_DIR
from backend.retriever import HybridRetriever

EVAL_DIR = BASE_DIR / "eval"

# 14 textbook questions with verified supporting PDF page ranges
EVAL_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "Q01",
        "category": "DC Circuits",
        "question": "According to James Fiore's DC Circuit Analysis textbook, what is Ohm's law (V = I * R) and how is it applied in a simple series circuit?",
        "expected_doc_id": "fiore_dc",
        "expected_pages": [79, 80, 82],
        "topic": "Ohm's Law (V=IR)",
    },
    {
        "id": "Q02",
        "category": "DC Circuits",
        "question": "How are the resistor color code bands decoded including tolerance and multiplier?",
        "expected_doc_id": "fiore_dc",
        "expected_pages": [54, 55, 56],
        "topic": "Resistor Color Code",
    },
    {
        "id": "Q03",
        "category": "DC Circuits",
        "question": "How does the Voltage Divider Rule (VDR) calculate voltage drops in a series resistive circuit?",
        "expected_doc_id": "fiore_dc",
        "expected_pages": [82, 83, 84, 85],
        "topic": "Voltage Divider Rule",
    },
    {
        "id": "Q04",
        "category": "DC Circuits",
        "question": "State Kirchhoff's Current Law (KCL) and the Current Divider Rule (CDR) for parallel branches.",
        "expected_doc_id": "fiore_dc",
        "expected_pages": [115, 116, 117, 118, 119, 120],
        "topic": "KCL & Current Divider",
    },
    {
        "id": "Q05",
        "category": "Network Theorems",
        "question": "What are the steps of the Superposition Theorem for multi-source DC linear circuits?",
        "expected_doc_id": "fiore_dc",
        "expected_pages": [177, 178, 179, 180],
        "topic": "Superposition Theorem",
    },
    {
        "id": "Q06",
        "category": "Network Theorems",
        "question": "How do you find the Thevenin equivalent voltage Eth and resistance Rth of a linear network?",
        "expected_doc_id": "fiore_dc",
        "expected_pages": [181, 182, 183, 184, 185, 186],
        "topic": "Thevenin's Theorem",
    },
    {
        "id": "Q07",
        "category": "Network Theorems",
        "question": "How does Norton's Theorem convert a circuit into an equivalent current source In and parallel resistance Rn?",
        "expected_doc_id": "fiore_dc",
        "expected_pages": [187, 188, 189, 190],
        "topic": "Norton's Theorem",
    },
    {
        "id": "Q08",
        "category": "Transients",
        "question": "In an RC circuit transient response, what is the time constant tau and how many time constants reach steady state?",
        "expected_doc_id": "fiore_dc",
        "expected_pages": [275, 276, 277, 278, 279],
        "topic": "RC Transient & Tau",
    },
    {
        "id": "Q09",
        "category": "Diodes",
        "question": "What is the Shockley diode equation and how do temperature and reverse saturation current Is affect it?",
        "expected_doc_id": "fiore_semi",
        "expected_pages": [32, 33, 34],
        "topic": "Shockley Equation",
    },
    {
        "id": "Q10",
        "category": "Diodes",
        "question": "Compare the three diode circuit models (ideal, constant voltage drop 0.7 V, and piecewise linear with bulk resistance).",
        "expected_doc_id": "fiore_semi",
        "expected_pages": [39, 40, 41],
        "topic": "Diode Circuit Models",
    },
    {
        "id": "Q11",
        "category": "Diodes",
        "question": "How does a Zener diode maintain voltage regulation in reverse breakdown?",
        "expected_doc_id": "fiore_semi",
        "expected_pages": [47, 48, 49, 78, 79, 80],
        "topic": "Zener Voltage Regulation",
    },
    {
        "id": "Q12",
        "category": "BJTs",
        "question": "What is the Early voltage VA on BJT collector characteristic curves and how does it relate to output impedance?",
        "expected_doc_id": "fiore_semi",
        "expected_pages": [97, 98],
        "topic": "Early Voltage (VA)",
    },
    {
        "id": "Q13",
        "category": "Power Amplifiers",
        "question": "What defines Class A amplifier operation, Q-point placement on the DC/AC load line, and maximum efficiency?",
        "expected_doc_id": "fiore_semi",
        "expected_pages": [200, 204, 205, 206, 207, 208, 209],
        "topic": "Class A Load Line",
    },
    {
        "id": "Q14",
        "category": "FETs",
        "question": "What is the pinch-off voltage Vp in a JFET and how does the depletion region control drain current Id?",
        "expected_doc_id": "fiore_semi",
        "expected_pages": [267, 268, 269, 270],
        "topic": "JFET Pinch-Off",
    },
    {
        "id": "Q15",
        "category": "Network Theorems",
        "question": "What does the Maximum Power Transfer Theorem state for load resistance RL relative to Thevenin resistance Rth?",
        "expected_doc_id": "fiore_dc",
        "expected_pages": [188, 189, 190],
        "topic": "Max Power Transfer",
    },
]


def _check_hit(results: list[dict[str, Any]], expected_doc_id: str, expected_pages: list[int]) -> tuple[bool, int | None]:
    expected_set = set(expected_pages)
    for rank, item in enumerate(results[:5], start=1):
        if item["doc_id"] == expected_doc_id and item["page"] in expected_set:
            return True, rank
    return False, None


def run_benchmark(retriever: HybridRetriever | None = None) -> dict[str, Any]:
    """Compare Vector-Only baseline vs Hybrid (Vector+BM25+RRF+Rerank) on the same 14 questions."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ret = retriever or HybridRetriever()
    ret.load()

    details: list[dict[str, Any]] = []
    base_hits = 0
    imp_hits = 0
    base_mrr_sum = 0.0
    imp_mrr_sum = 0.0
    base_latencies: list[float] = []
    imp_latencies: list[float] = []

    for q in EVAL_QUESTIONS:
        query = q["question"]
        exp_doc = q["expected_doc_id"]
        exp_pages = q["expected_pages"]

        t0 = time.time()
        vec_res = ret.vector_search(query, top_k=5)
        base_lat = (time.time() - t0) * 1000.0
        base_latencies.append(base_lat)

        imp_out = ret.hybrid_rerank(query, candidate_pool=25, rrf_top_n=15, final_top_k=5)
        imp_res = imp_out["top_5"]
        imp_lat = imp_out["latency_ms"]
        imp_latencies.append(imp_lat)

        b_hit, b_rank = _check_hit(vec_res, exp_doc, exp_pages)
        i_hit, i_rank = _check_hit(imp_res, exp_doc, exp_pages)

        if b_hit:
            base_hits += 1
            base_mrr_sum += 1.0 / b_rank
        if i_hit:
            imp_hits += 1
            imp_mrr_sum += 1.0 / i_rank

        details.append(
            {
                "id": q["id"],
                "category": q["category"],
                "topic": q["topic"],
                "question": query,
                "expected_doc_id": exp_doc,
                "expected_pages": exp_pages,
                "baseline_hit": b_hit,
                "baseline_rank": b_rank,
                "baseline_top_pages": [f"{c['short_title'].split()[1]} p.{c['page']}" for c in vec_res[:5]],
                "improved_hit": i_hit,
                "improved_rank": i_rank,
                "improved_top_pages": [f"{c['short_title'].split()[1]} p.{c['page']}" for c in imp_res[:5]],
            }
        )

    n = len(EVAL_QUESTIONS)
    base_hit_rate = round(base_hits / n * 100.0, 1)
    imp_hit_rate = round(imp_hits / n * 100.0, 1)
    base_mrr = round(base_mrr_sum / n, 3)
    imp_mrr = round(imp_mrr_sum / n, 3)

    output = {
        "status": "completed",
        "num_questions": n,
        "summary": {
            "baseline": {
                "method": "Vector-Only (BGE-small + FAISS)",
                "hits_at_5": base_hits,
                "total": n,
                "hit_rate_at_5": base_hit_rate,
                "mrr_at_5": base_mrr,
                "avg_latency_ms": round(sum(base_latencies) / n, 1),
            },
            "improved": {
                "method": "Hybrid (FAISS + BM25 + RRF Top-15 + Cross-Encoder Reranker Top-5)",
                "hits_at_5": imp_hits,
                "total": n,
                "hit_rate_at_5": imp_hit_rate,
                "mrr_at_5": imp_mrr,
                "avg_latency_ms": round(sum(imp_latencies) / n, 1),
            },
            "delta_hit_rate_pp": round(imp_hit_rate - base_hit_rate, 1),
            "delta_mrr": round(imp_mrr - base_mrr, 3),
        },
        "details": details,
    }

    with open(EVAL_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return output


if __name__ == "__main__":
    res = run_benchmark()
    s = res["summary"]
    print(f"\n=== EVALUATION SUMMARY ({res['num_questions']} QUESTIONS) ===")
    print(f"Baseline (Vector-Only):   {s['baseline']['hits_at_5']}/{s['baseline']['total']} = {s['baseline']['hit_rate_at_5']}% Hit@5 | MRR@5 = {s['baseline']['mrr_at_5']}")
    print(f"Improved (Hybrid+Rerank): {s['improved']['hits_at_5']}/{s['improved']['total']} = {s['improved']['hit_rate_at_5']}% Hit@5 | MRR@5 = {s['improved']['mrr_at_5']}")
    print(f"Improvement: +{s['delta_hit_rate_pp']} pp Hit@5 | +{s['delta_mrr']} MRR@5\n")
    for d in res["details"]:
        b = f"HIT@{d['baseline_rank']}" if d["baseline_hit"] else "MISS"
        i = f"HIT@{d['improved_rank']}" if d["improved_hit"] else "MISS"
        print(f"{d['id']} ({d['topic']:22s}): Baseline={b:6s} | Improved={i:6s} | Top={d['improved_top_pages'][:3]}")
