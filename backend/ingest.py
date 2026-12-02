"""PDF ingestion, section-aware chunking, BGE FAISS indexing, and BM25 indexing."""

from __future__ import annotations

import json
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import pickle
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pymupdf
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

TEXTBOOK_CATALOG: dict[str, dict[str, str]] = {
    "Fiore_DC_Electrical_Circuit_Analysis.pdf": {
        "doc_id": "fiore_dc",
        "doc_title": "DC Electrical Circuit Analysis (James M. Fiore)",
        "short_title": "Fiore DC Circuit Analysis",
    },
    "Fiore_Semiconductor_Devices.pdf": {
        "doc_id": "fiore_semi",
        "doc_title": "Semiconductor Devices: Theory and Application (James M. Fiore)",
        "short_title": "Fiore Semiconductor Devices",
    },
    "Electronics_Reference_Pack.pdf": {
        "doc_id": "ref_pack",
        "doc_title": "Electronics Reference Pack",
        "short_title": "Electronics Reference Pack",
    },
}

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHAPTER_RE = re.compile(r"^(Chapter\s+\d+\s*:\s*.+)$", re.IGNORECASE)
SECTION_RE = re.compile(r"^(\d+\.\d+(?:\.\d+)?\s+[A-Z][^\n]{2,90})$")
REF_HEADING_RE = re.compile(
    r"^(Voltage, current and power|Resistor networks|Kirchhoff[’']s laws|"
    r"Capacitors and RC timing|Diodes and LEDs|Operational amplifiers)$",
    re.IGNORECASE,
)


def tokenize_electronics(text: str) -> list[str]:
    """Electronics-aware tokenizer with accent folding and SI symbol normalization."""
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_folded = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    normalized = (
        ascii_folded.replace("µ", "u")
        .replace("μ", "u")
        .replace("Ω", " ohm ")
        .replace("−", "-")
        .replace("–", "-")
        .replace("×", " * ")
    )
    tokens = re.findall(r"[a-zA-Z0-9_]+(?:\.[0-9]+)?", normalized.lower())
    return [t for t in tokens if len(t) > 0]


def clean_page_text(raw_text: str) -> str:
    """Clean PDF artifacts while preserving equations, units, and paragraph breaks."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin hyphenated line-breaks (e.g. "resis-\ntor" -> "resistor")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Remove isolated page number footers like "\n100\n" or "Electronics Reference Pack 1 / 6"
    text = re.sub(r"Electronics Reference Pack\s+\d+\s*/\s*\d+", "", text)
    lines = [ln.strip() for ln in text.split("\n")]
    # Drop trailing standalone page number if present
    if lines and re.fullmatch(r"\d{1,4}", lines[-1]):
        lines.pop()
    cleaned_lines: list[str] = []
    for ln in lines:
        if not ln:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
        else:
            cleaned_lines.append(ln)
    return "\n".join(cleaned_lines).strip()


def detect_chunk_type(text: str, section: str) -> str:
    """Classify chunk for smart presentation & filtering."""
    low = text.lower()
    sec_low = section.lower()
    if "exercises" in sec_low or "review questions" in sec_low or re.search(r"^\d+\.\s+for the circuit", low, re.M):
        return "exercise"
    if "example" in low[:180] or "worked example" in low:
        return "worked_example"
    if "summary" in sec_low:
        return "summary"
    if "=" in text and any(u in low for u in ["ohm", "ω", "volt", "amp", "watt", "farad", "gain", "rc"]):
        return "formula_concept"
    return "concept"


def split_into_chunks(text: str, max_words: int = 240, overlap_words: int = 45) -> list[str]:
    """Split a single page's cleaned text into overlapping chunks without crossing page boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []

    # Flatten into sentences/lines if a single paragraph is huge
    units: list[str] = []
    for p in paragraphs:
        p_single = re.sub(r"\s+", " ", p).strip()
        if len(p_single.split()) > max_words:
            parts = re.split(r"(?<=[.!?])\s+", p_single)
            units.extend([pt.strip() for pt in parts if pt.strip()])
        else:
            units.append(p_single)

    chunks: list[str] = []
    current_words: list[str] = []
    for unit in units:
        u_words = unit.split()
        if current_words and len(current_words) + len(u_words) > max_words:
            chunks.append(" ".join(current_words))
            current_words = current_words[-overlap_words:] if overlap_words > 0 else []
        current_words.extend(u_words)

    if current_words:
        tail = " ".join(current_words)
        if not chunks or len(tail.split()) >= 25 or len(chunks[-1].split()) + len(tail.split()) > max_words + 40:
            chunks.append(tail)
        else:
            chunks[-1] = chunks[-1] + " " + tail
    return chunks


def find_pdf_path(filename: str) -> Path | None:
    """Locate PDF in workspace root or pdfs/ subdirectory."""
    for candidate in [BASE_DIR / filename, BASE_DIR / "pdfs" / filename]:
        if candidate.exists():
            return candidate
    return None


def extract_chunks_from_pdfs(include_reference_pack: bool = True) -> list[dict[str, Any]]:
    """Extract section-aware, page-accurate chunks from all available textbooks."""
    all_chunks: list[dict[str, Any]] = []
    chunk_counter = 0

    for filename, meta in TEXTBOOK_CATALOG.items():
        if not include_reference_pack and meta["doc_id"] == "ref_pack":
            continue
        pdf_path = find_pdf_path(filename)
        if pdf_path is None:
            print(f"[warn] Missing PDF: {filename}")
            continue

        doc = pymupdf.open(pdf_path)
        current_chapter = "Front Matter"
        current_section = "Introduction"
        in_toc_pages = False

        for page_idx in range(len(doc)):
            page_num = page_idx + 1  # 1-indexed PDF page number
            raw_text = doc[page_idx].get_text("text")
            cleaned = clean_page_text(raw_text)
            if len(cleaned) < 40:
                continue

            # Skip front-matter Table of Contents dot-leader pages from noisy chunking
            dot_leader_count = len(re.findall(r"\.\s\.\s\.", cleaned))
            if dot_leader_count >= 5:
                in_toc_pages = True
                continue
            if in_toc_pages and page_num < 16 and "Table of Contents" in cleaned:
                continue
            in_toc_pages = False

            # Update chapter & section trackers from lines on this page
            for ln in cleaned.split("\n")[:15]:
                ln_s = ln.strip()
                if CHAPTER_RE.match(ln_s):
                    current_chapter = ln_s
                    current_section = ln_s
                elif SECTION_RE.match(ln_s) and ". . ." not in ln_s:
                    current_section = ln_s
                elif meta["doc_id"] == "ref_pack" and REF_HEADING_RE.match(ln_s):
                    current_chapter = "Electronics Reference Pack"
                    current_section = ln_s
                elif ln_s in {"Summary", "Exercises", "Review Questions"}:
                    current_section = f"{current_chapter} — {ln_s}"

            page_chunks = split_into_chunks(cleaned, max_words=230, overlap_words=40)
            for sub_idx, chunk_text in enumerate(page_chunks):
                if len(chunk_text) < 45:
                    continue
                chunk_counter += 1
                chunk_type = detect_chunk_type(chunk_text, current_section)
                all_chunks.append(
                    {
                        "chunk_id": f"{meta['doc_id']}_p{page_num}_{sub_idx}",
                        "doc_id": meta["doc_id"],
                        "doc_title": meta["doc_title"],
                        "short_title": meta["short_title"],
                        "source_file": filename,
                        "page": page_num,
                        "chapter": current_chapter,
                        "section": current_section,
                        "chunk_type": chunk_type,
                        "text": chunk_text,
                    }
                )

        doc.close()
        print(f"[ingest] Extracted {meta['short_title']}: running total {len(all_chunks)} chunks")

    return all_chunks


def build_indices(include_reference_pack: bool = True) -> dict[str, Any]:
    """Run full ingestion pipeline: chunks.jsonl + FAISS BGE index + BM25 index."""
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    chunks = extract_chunks_from_pdfs(include_reference_pack=include_reference_pack)
    if not chunks:
        raise RuntimeError("No chunks extracted. Ensure textbook PDFs are in the project root or pdfs/ directory.")

    chunks_path = DATA_DIR / "chunks.jsonl"
    with open(chunks_path, "w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    print(f"[ingest] Saved {len(chunks)} chunks to {chunks_path}")

    # Build BM25 index
    tokenized_corpus = [tokenize_electronics(f"{c['section']} {c['text']}") for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(DATA_DIR / "bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "tokenized_corpus": tokenized_corpus}, f)
    print("[ingest] Built BM25 index")

    # Build BGE embeddings + FAISS IndexFlatIP
    print(f"[ingest] Embedding {len(chunks)} chunks with {EMBEDDING_MODEL}...")
    embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
    passages = [f"{c['short_title']} | {c['section']} | {c['text']}" for c in chunks]
    vectors = np.array(list(embedder.embed(passages, batch_size=64)), dtype=np.float32)

    # L2 normalize for exact cosine similarity via Inner Product
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(DATA_DIR / "faiss.index"))
    print(f"[ingest] Built FAISS IndexFlatIP ({vectors.shape[0]} x {vectors.shape[1]})")

    by_book: dict[str, int] = {}
    for c in chunks:
        by_book[c["short_title"]] = by_book.get(c["short_title"], 0) + 1

    manifest = {
        "total_chunks": len(chunks),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": int(vectors.shape[1]),
        "chunks_by_book": by_book,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    with open(DATA_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[ingest] Complete in {manifest['elapsed_seconds']}s: {manifest}")
    return manifest


if __name__ == "__main__":
    build_indices(include_reference_pack=True)
