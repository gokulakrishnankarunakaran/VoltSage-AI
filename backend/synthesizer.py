"""Grounded Answer Synthesizer: Works 100% offline (extractive-grounded) or with Gemini/OpenAI/Groq/Ollama."""

from __future__ import annotations

import os
import re
from typing import Any

import httpx

from backend.ingest import tokenize_electronics
from backend.retriever import DOMAIN_STOPWORDS


def _select_key_sentences(query: str, chunks: list[dict[str, Any]], max_sentences: int = 5) -> list[dict[str, Any]]:
    """Select the highest-signal grounded sentences from the top-5 reranked chunks."""
    q_terms = {t for t in tokenize_electronics(query) if t not in DOMAIN_STOPWORDS and len(t) > 1}
    scored_sents: list[tuple[float, dict[str, Any]]] = []
    seen_norm: set[str] = set()

    for rank, ch in enumerate(chunks, start=1):
        # Split into sentences cleanly
        raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", ch["text"])
        for sent in raw_sents:
            s = sent.strip()
            if len(s) < 35 or len(s) > 380:
                continue
            # Skip raw exercise question prompts
            if re.match(r"^\d+\.\s+(For the circuit|Given the circuit|Determine|Find)\b", s, re.I):
                continue
            if "Figure " in s and len(s) < 55:
                continue

            norm_key = re.sub(r"\W+", "", s.lower())[:60]
            if norm_key in seen_norm:
                continue
            seen_norm.add(norm_key)

            s_tokens = set(tokenize_electronics(s))
            overlap = len(q_terms & s_tokens)
            has_eq = 1.0 if ("=" in s or "law" in s.lower() or "formula" in s.lower()) else 0.0
            rank_weight = (6 - rank) * 0.45
            type_bonus = 0.6 if ch.get("chunk_type") != "exercise" else -1.5
            score = overlap * 1.4 + has_eq * 0.8 + rank_weight + type_bonus
            scored_sents.append(
                (
                    score,
                    {
                        "sentence": s,
                        "short_title": ch["short_title"],
                        "doc_title": ch["doc_title"],
                        "doc_id": ch["doc_id"],
                        "page": ch["page"],
                        "section": ch["section"],
                    },
                )
            )

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored_sents[:max_sentences]]


def build_offline_answer(
    query: str,
    retrieval: dict[str, Any],
    calc_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Generate a structured, strictly grounded answer without needing an external LLM key."""
    top_5 = retrieval.get("top_5", [])
    has_evidence = retrieval.get("has_evidence", False)

    if not has_evidence and not calc_result:
        return {
            "mode": "offline_grounded",
            "answered": False,
            "answer_markdown": (
                "**Not Found in Provided Textbooks**\n\n"
                "I could not find reliable supporting evidence for this question in "
                "**DC Electrical Circuit Analysis (James M. Fiore)**, "
                "**Semiconductor Devices: Theory and Application (James M. Fiore)**, "
                "or the **Electronics Reference Pack**.\n\n"
                "Try asking about Ohm's law, Kirchhoff's laws, series/parallel networks, "
                "Thevenin's theorem, RC/RL transients, diodes/LEDs, BJTs, FETs, or op-amps."
            ),
            "citations": [],
        }

    lines: list[str] = []
    citations_used: list[dict[str, Any]] = []
    seen_cites: set[tuple[str, int]] = set()

    def add_cite(doc_id: str, short_title: str, doc_title: str, page: int, section: str) -> None:
        key = (doc_id, page)
        if key not in seen_cites:
            seen_cites.add(key)
            citations_used.append(
                {
                    "doc_id": doc_id,
                    "short_title": short_title,
                    "doc_title": doc_title,
                    "page": page,
                    "section": section,
                }
            )

    if calc_result and calc_result.get("detected"):
        lines.append(f"### SymPy Verified Solution — {calc_result['problem_type']}")
        for res in calc_result.get("results", []):
            lines.append(f"- **{res['label']}:** `{res['value']}`")
        cite = calc_result.get("citation")
        if cite:
            lines.append(
                f"\n*Formula Source:* **{cite['book']}, PDF p. {cite['page']}** ({cite['formula_name']})"
                + (f" — also in *{cite['alt_ref']}*" if cite.get("alt_ref") else "")
            )
            add_cite(cite["doc_id"], cite["book"].split(" (")[0], cite["book"], cite["page"], cite["formula_name"])
        lines.append("")

    if has_evidence and top_5:
        selected = _select_key_sentences(query, top_5, max_sentences=4)
        if selected:
            lines.append("### Textbook Explanation")
            for item in selected:
                lines.append(
                    f"- {item['sentence']} **[{item['short_title']}, PDF p. {item['page']}]**"
                )
                add_cite(
                    item["doc_id"],
                    item["short_title"],
                    item["doc_title"],
                    item["page"],
                    item["section"],
                )
        else:
            best = top_5[0]
            excerpt = best["text"][:420].rstrip() + ("..." if len(best["text"]) > 420 else "")
            lines.append(
                f"### Textbook Reference\n{excerpt} **[{best['short_title']}, PDF p. {best['page']}]**"
            )
            add_cite(best["doc_id"], best["short_title"], best["doc_title"], best["page"], best["section"])

    return {
        "mode": "offline_grounded",
        "answered": True,
        "answer_markdown": "\n".join(lines).strip(),
        "citations": citations_used,
    }


async def synthesize_with_llm(
    query: str,
    retrieval: dict[str, Any],
    calc_result: dict[str, Any] | None,
    provider: str = "none",
    api_key: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Synthesize a grounded answer using Gemini / OpenAI / Groq / Ollama, or fall back to offline mode."""
    has_evidence = retrieval.get("has_evidence", False)
    top_5 = retrieval.get("top_5", [])

    if not has_evidence and not calc_result:
        return build_offline_answer(query, retrieval, calc_result)

    provider = (provider or "none").lower().strip()
    if provider == "none":
        # Check environment fallback
        if os.getenv("GEMINI_API_KEY"):
            provider = "gemini"
            api_key = api_key or os.getenv("GEMINI_API_KEY")
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
            api_key = api_key or os.getenv("OPENAI_API_KEY")

    if provider == "none" or (provider != "ollama" and not api_key):
        return build_offline_answer(query, retrieval, calc_result)

    context_blocks = []
    for i, ch in enumerate(top_5, start=1):
        context_blocks.append(
            f"[Source {i}] {ch['doc_title']} | PDF Page {ch['page']} | Section: {ch['section']}\n{ch['text']}"
        )
    context_text = "\n\n".join(context_blocks)

    sympy_block = ""
    if calc_result and calc_result.get("detected"):
        sympy_lines = "\n".join(f"- {r['label']}: {r['value']}" for r in calc_result["results"])
        cite = calc_result.get("citation")
        cite_str = f"{cite['book']}, PDF p. {cite['page']}" if cite else "Symbolic math"
        sympy_block = (
            f"\n\n[SymPy Verified Calculation - {calc_result['problem_type']}]\n"
            f"Formula Source: {cite_str}\nResults:\n{sympy_lines}\n"
            f"Steps:\n" + "\n".join(calc_result.get("steps", []))
        )

    system_prompt = (
        "You are VoltSage AI, a rigorous Electronics Book Assistant for B.E./diploma electronics students.\n"
        "STRICT GROUNDING RULES:\n"
        "1. Answer ONLY using the provided textbook excerpts and SymPy verified calculation below.\n"
        "2. Always cite the exact textbook short title and PDF page number inline as [Book Title, PDF p. X].\n"
        "3. If the excerpts do not contain enough information to answer, clearly state that the answer cannot be found in the textbooks.\n"
        "4. Present numerical solutions clearly using the SymPy-verified values and cite the formula's textbook source."
    )
    user_prompt = f"Student Question: {query}\n\nTextbook Context (Top-5 Reranked):\n{context_text}{sympy_block}"

    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            if provider == "gemini":
                mdl = model or "gemini-2.5-flash"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"
                resp = await client.post(
                    url,
                    json={
                        "system_instruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": 0.15, "maxOutputTokens": 700},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
            elif provider in {"openai", "groq"}:
                base_url = (
                    "https://api.groq.com/openai/v1/chat/completions"
                    if provider == "groq"
                    else "https://api.openai.com/v1/chat/completions"
                )
                mdl = model or ("llama-3.3-70b-versatile" if provider == "groq" else "gpt-4o-mini")
                resp = await client.post(
                    base_url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": mdl,
                        "temperature": 0.15,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
            elif provider == "ollama":
                mdl = model or "llama3.2"
                resp = await client.post(
                    "http://localhost:11434/api/chat",
                    json={
                        "model": mdl,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                text = resp.json()["message"]["content"]
            else:
                return build_offline_answer(query, retrieval, calc_result)

        citations = [
            {
                "doc_id": ch["doc_id"],
                "short_title": ch["short_title"],
                "doc_title": ch["doc_title"],
                "page": ch["page"],
                "section": ch["section"],
            }
            for ch in top_5
        ]
        return {
            "mode": f"llm_{provider}",
            "answered": True,
            "answer_markdown": text.strip(),
            "citations": citations,
        }
    except Exception as exc:
        offline = build_offline_answer(query, retrieval, calc_result)
        offline["llm_fallback_note"] = f"LLM call failed ({exc}); served verified offline grounded response."
        return offline
