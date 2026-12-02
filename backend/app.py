"""FastAPI application serving VoltSage AI API and interactive web workbench."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pymupdf
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.calculator import solve_circuit_lab, solve_numerical_query
from backend.ingest import BASE_DIR, DATA_DIR, TEXTBOOK_CATALOG, find_pdf_path, tokenize_electronics
from backend.retriever import DOMAIN_STOPWORDS, HybridRetriever
from backend.synthesizer import synthesize_with_llm

FRONTEND_DIR = BASE_DIR / "frontend"
EVAL_DIR = BASE_DIR / "eval"

DOC_ID_TO_FILE = {meta["doc_id"]: fname for fname, meta in TEXTBOOK_CATALOG.items()}

app = FastAPI(title="VoltSage AI — Electronics Book Assistant", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = HybridRetriever()


class ChatRequest(BaseModel):
    query: str
    retrieval_mode: str = "hybrid_rerank"  # "hybrid_rerank" | "vector_only"
    doc_filter: str | None = None
    provider: str = "none"
    api_key: str | None = None
    model: str | None = None


class CircuitLabRequest(BaseModel):
    circuit_type: str
    params: dict[str, Any]


@app.on_event("startup")
def _warmup() -> None:
    if (DATA_DIR / "chunks.jsonl").exists():
        try:
            retriever.load()
        except Exception as exc:
            print(f"[warn] Retriever warmup deferred: {exc}")


@app.get("/api/health")
def health() -> dict[str, Any]:
    manifest_path = DATA_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    available_pdfs = {
        meta["doc_id"]: find_pdf_path(fname) is not None for fname, meta in TEXTBOOK_CATALOG.items()
    }
    return {
        "status": "ok",
        "manifest": manifest,
        "available_pdfs": available_pdfs,
        "env_llm_configured": bool(os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")),
    }


@app.post("/api/chat")
async def chat(req: ChatRequest) -> dict[str, Any]:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    doc_filter = req.doc_filter if req.doc_filter and req.doc_filter != "all" else None

    if req.retrieval_mode == "vector_only":
        vec_top5 = retriever.vector_search(query, top_k=5, doc_filter=doc_filter)
        best_vec = max((c["vector_score"] for c in vec_top5), default=0.0)
        q_terms = [t for t in tokenize_electronics(query) if t not in DOMAIN_STOPWORDS and len(t) > 2]
        top_text = " ".join(c["text"].lower() for c in vec_top5)
        overlap = sum(1 for t in q_terms if t in top_text) / max(len(q_terms), 1) if q_terms else 0.0
        has_ev = best_vec >= 0.56 and overlap >= 0.35
        retrieval = {
            "top_5": [
                {
                    **c,
                    "final_rank": i + 1,
                    "rrf_rank": i + 1,
                    "rrf_score": c["vector_score"],
                    "rerank_score": c["vector_score"],
                    "bm25_rank": None,
                    "bm25_score": 0.0,
                    "rank_delta": 0,
                }
                for i, c in enumerate(vec_top5)
            ],
            "rrf_top_15": [],
            "has_evidence": has_ev,
            "confidence": round(min(99.0, max(10.0, best_vec * 100.0)), 1) if has_ev else 15.0,
            "latency_ms": 0.0,
        }
    else:
        retrieval = retriever.hybrid_rerank(query, doc_filter=doc_filter)

    calc_result = solve_numerical_query(query)
    synthesis = await synthesize_with_llm(
        query=query,
        retrieval=retrieval,
        calc_result=calc_result,
        provider=req.provider,
        api_key=req.api_key,
        model=req.model,
    )

    return {
        "query": query,
        "retrieval_mode": req.retrieval_mode,
        "answer_markdown": synthesis["answer_markdown"],
        "answered": synthesis["answered"],
        "synthesis_mode": synthesis["mode"],
        "llm_fallback_note": synthesis.get("llm_fallback_note"),
        "citations": synthesis["citations"],
        "calculation": calc_result,
        "retrieval": {
            "top_5": retrieval["top_5"],
            "rrf_top_15": retrieval.get("rrf_top_15", []),
            "has_evidence": retrieval["has_evidence"],
            "confidence": retrieval["confidence"],
            "latency_ms": retrieval.get("latency_ms", 0.0),
        },
    }


@app.post("/api/circuit-lab")
def circuit_lab(req: CircuitLabRequest) -> dict[str, Any]:
    return solve_circuit_lab(req.circuit_type, req.params)


@lru_cache(maxsize=64)
def _render_pdf_page_png(doc_id: str, page_num: int, highlight_query: str = "") -> bytes:
    filename = DOC_ID_TO_FILE.get(doc_id)
    if not filename:
        raise HTTPException(status_code=404, detail=f"Unknown document id: {doc_id}")
    pdf_path = find_pdf_path(filename)
    if not pdf_path:
        raise HTTPException(status_code=404, detail=f"PDF file not found on disk: {filename}")

    doc = pymupdf.open(pdf_path)
    if page_num < 1 or page_num > len(doc):
        doc.close()
        raise HTTPException(status_code=400, detail=f"Page {page_num} out of range (1..{len(doc)})")

    page = doc[page_num - 1]
    if highlight_query:
        terms = [
            t for t in tokenize_electronics(highlight_query)
            if t not in DOMAIN_STOPWORDS and len(t) >= 4
        ][:6]
        for term in terms:
            rects = page.search_for(term)
            for rect in rects[:8]:
                annot = page.add_highlight_annot(rect)
                annot.set_colors(stroke=(0.0, 0.88, 1.0))
                annot.update()

    pix = page.get_pixmap(dpi=135, alpha=False)
    png_bytes = pix.tobytes("png")
    doc.close()
    return png_bytes


@app.get("/api/page-image/{doc_id}/{page}")
def get_page_image(doc_id: str, page: int, q: str = Query(default="")) -> Response:
    png_bytes = _render_pdf_page_png(doc_id, page, q[:120])
    return Response(content=png_bytes, media_type="image/png")


@app.get("/api/page-text/{doc_id}/{page}")
def get_page_text(doc_id: str, page: int) -> dict[str, Any]:
    filename = DOC_ID_TO_FILE.get(doc_id)
    if not filename:
        raise HTTPException(status_code=404, detail="Unknown document")
    pdf_path = find_pdf_path(filename)
    if not pdf_path:
        raise HTTPException(status_code=404, detail="PDF not found on disk")
    doc = pymupdf.open(pdf_path)
    if page < 1 or page > len(doc):
        doc.close()
        raise HTTPException(status_code=400, detail="Page out of range")
    text = doc[page - 1].get_text("text")
    total_pages = len(doc)
    doc.close()
    return {
        "doc_id": doc_id,
        "doc_title": TEXTBOOK_CATALOG[filename]["doc_title"],
        "page": page,
        "total_pages": total_pages,
        "text": text,
    }


@app.get("/api/eval-results")
def get_eval_results() -> dict[str, Any]:
    results_path = EVAL_DIR / "benchmark_results.json"
    if results_path.exists():
        return json.loads(results_path.read_text(encoding="utf-8"))
    return {"status": "not_run", "summary": None, "details": []}


@app.post("/api/eval-run")
def run_eval_live() -> dict[str, Any]:
    from backend.evaluate import run_benchmark

    return run_benchmark(retriever=retriever)


@app.get("/api/quiz")
def get_quiz() -> dict[str, Any]:
    quiz_questions = [
        {
            "id": 1,
            "topic": "Ohm's Law & Power",
            "question": "A 12 V DC source drives a 3 kΩ resistor. What are the current and power dissipated?",
            "options": ["4 mA and 48 mW", "36 mA and 432 mW", "4 A and 48 W", "0.25 mA and 3 mW"],
            "answer_index": 0,
            "citation": {"doc_id": "fiore_dc", "short_title": "Fiore DC Circuit Analysis", "page": 79},
            "explanation": "Using Ohm's law I = V / R = 12 V / 3,000 Ω = 0.004 A = 4 mA, and P = V × I = 12 V × 0.004 A = 48 mW.",
        },
        {
            "id": 2,
            "topic": "Voltage Divider Rule",
            "question": "When a resistive load RL is connected across the lower resistor R2 of a voltage divider, what happens to Vout?",
            "options": [
                "Vout increases because total current drops",
                "Vout stays identical regardless of RL",
                "Vout decreases because RL appears in parallel with R2",
                "Vout drops to zero for any finite RL",
            ],
            "answer_index": 2,
            "citation": {"doc_id": "fiore_dc", "short_title": "Fiore DC Circuit Analysis", "page": 81},
            "explanation": "A load RL from output to ground is in parallel with R2, lowering the effective lower resistance (R2 || RL) and reducing Vout.",
        },
        {
            "id": 3,
            "topic": "PN Junction & Silicon Diode",
            "question": "In the simplified constant-drop model, what is the typical forward voltage barrier of a silicon PN junction diode?",
            "options": ["0.3 V", "0.7 V", "1.4 V", "3.3 V"],
            "answer_index": 1,
            "citation": {"doc_id": "fiore_semi", "short_title": "Fiore Semiconductor Devices", "page": 40},
            "explanation": "A silicon diode requires approximately 0.7 V forward bias to overcome its barrier potential in the simplified second approximation model.",
        },
        {
            "id": 4,
            "topic": "RC Transient Response",
            "question": "After one time constant (t = τ = R × C), a capacitor charging from 0 V toward Vs reaches approximately what percentage of Vs?",
            "options": ["36.8%", "50.0%", "63.2%", "99.3%"],
            "answer_index": 2,
            "citation": {"doc_id": "fiore_dc", "short_title": "Fiore DC Circuit Analysis", "page": 276},
            "explanation": "Vc(τ) = Vs × (1 - e^-1) ≈ 0.632 × Vs (63.2%). After 5τ it reaches 99.3%.",
        },
        {
            "id": 5,
            "topic": "BJT Regions of Operation",
            "question": "For an NPN BJT to operate in the linear/active amplification region, how must its junctions be biased?",
            "options": [
                "Both base-emitter and collector-base forward biased",
                "Base-emitter forward biased and collector-base reverse biased",
                "Both junctions reverse biased",
                "Base-emitter reverse biased and collector-base forward biased",
            ],
            "answer_index": 1,
            "citation": {"doc_id": "fiore_semi", "short_title": "Fiore Semiconductor Devices", "page": 78},
            "explanation": "In active mode, the base-emitter junction is forward biased (~0.7 V) while the collector-base junction is reverse biased.",
        },
        {
            "id": 6,
            "topic": "Operational Amplifiers",
            "question": "An inverting op-amp has Rin = 10 kΩ and Rf = 47 kΩ. With Vin = 0.2 V (within supply rails), what is the output magnitude?",
            "options": ["0.94 V (inverted: -0.94 V)", "1.14 V", "0.043 V", "4.70 V"],
            "answer_index": 0,
            "citation": {"doc_id": "ref_pack", "short_title": "Electronics Reference Pack", "page": 6},
            "explanation": "Inverting gain Av = -Rf / Rin = -47 kΩ / 10 kΩ = -4.7, so Vout = -4.7 × 0.2 V = -0.94 V.",
        },
    ]
    return {"questions": quiz_questions}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not built yet.")
    return FileResponse(str(index_path))
