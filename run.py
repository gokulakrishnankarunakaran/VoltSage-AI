"""One-command launcher for VoltSage AI Electronics Book Assistant."""

from __future__ import annotations

import os
import webbrowser
from pathlib import Path
from threading import Timer

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import uvicorn

from backend.ingest import DATA_DIR, build_indices


def main() -> None:
    chunks_ok = (DATA_DIR / "chunks.jsonl").exists()
    faiss_ok = (DATA_DIR / "faiss.index").exists()
    bm25_ok = (DATA_DIR / "bm25.pkl").exists()

    if not (chunks_ok and faiss_ok and bm25_ok):
        print("[startup] Indices not found. Building chunks.jsonl, FAISS, and BM25 indices from PDFs...")
        build_indices(include_reference_pack=True)

    port = int(os.getenv("PORT", "8000"))
    url = f"http://127.0.0.1:{port}"
    print(f"[startup] Launching VoltSage AI at {url}")
    if os.getenv("NO_BROWSER", "0") != "1":
        Timer(1.5, lambda: webbrowser.open(url)).start()

    uvicorn.run("backend.app:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
