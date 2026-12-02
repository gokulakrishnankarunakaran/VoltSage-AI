# ⚡ VoltSage AI — Interactive Electronics Book Assistant & Symbolic Lab

> Built for the **EDIO × SVCE AI & Research Internship Challenge** using James M. Fiore's *DC Electrical Circuit Analysis* and *Semiconductor Devices: Theory and Application* (plus optional *Electronics Reference Pack*).

VoltSage AI is a grounded electronics study assistant and interactive circuit workbench that answers conceptual and numerical questions directly from the provided textbooks, cites the exact **textbook title and PDF page number**, renders the **actual textbook PDF page with highlighted evidence** side-by-side, solves numerical problems step-by-step with **SymPy**, and refuses gracefully when evidence is missing.

---

## ✨ Key Features

1. **Hybrid Retrieval + Cross-Encoder Reranking (`Top-15 → Best-5`)**:
   - **Dense Retrieval**: `BAAI/bge-small-en-v1.5` (ONNX via `fastembed`) + `FAISS IndexFlatIP` over 1,492 page-locked, section-aware chunks.
   - **Lexical Retrieval**: Electronics-aware `BM25Okapi` with Unicode accent folding (`Thevenin` ↔ `Thévenin`) and SI unit normalization (`kΩ`, `µF`, `mA`).
   - **RRF Fusion & Reranking**: Combines Top-25 Dense + Top-25 BM25 via Reciprocal Rank Fusion into **Top-15 candidates**, then reranks with `Xenova/ms-marco-MiniLM-L-6-v2` Cross-Encoder to pass the **Best-5** passages to the synthesizer.
   - **Missing Evidence Gate**: Detects out-of-domain queries (e.g., cooking recipes or general trivia) via calibrated Cross-Encoder logits and refuses honestly.
2. **Live PDF Citation & Evidence Inspector**:
   - Clicking any `[Book Title, PDF p. X]` pill renders the **exact PDF page image** via PyMuPDF with cyan search-term highlights directly on the page, alongside a **Pipeline X-Ray** showing Vector rank, BM25 rank, RRF score, Reranker score, and rank shift (`↑`).
3. **SymPy Symbolic & Numerical Calculator**:
   - Automatically detects Ohm's law, series/parallel networks, unloaded/loaded voltage dividers, RC transients ($\tau$, charging/discharging), diode/LED series resistors, op-amp gain, and general expressions—normalizing SI units (`kΩ`, `mA`, `µF`) and citing the textbook formula source.
4. **Interactive Circuit & SymPy Lab**:
   - 5 live SVG circuit sandboxes (**Voltage Divider**, **RC Transient Simulator**, **LED Resistor Designer**, **Op-Amp Gain & Rail Clipping**, **BJT Voltage-Divider Bias**) with interactive sliders, real-time SVG waveforms/transfer curves, and LaTeX KaTeX derivations.
5. **100% Zero-API-Key Offline Mode + Optional LLM Upgrade**:
   - Works completely offline out-of-the-box with grounded extractive synthesis + SymPy, and optionally connects to **Gemini**, **OpenAI**, **Groq**, or **Ollama** via `.env` or the UI settings modal.
6. **Evaluation Benchmark & Quick Quiz**:
   - Built-in 15-question retrieval benchmark comparing Baseline (Vector-Only) vs. Improved (Hybrid + Rerank) Top-5 Hit Rate and MRR@5, plus a 6-question textbook-cited quiz.

---

## 🏗 System Architecture

```mermaid
flowchart LR
    PDFs["Textbook PDFs<br/>(Excluded from Git)"] --> Ingest["PyMuPDF Section Chunker<br/>chunks.jsonl (1,492 chunks)"]
    Ingest --> Dense["FAISS IndexFlatIP<br/>(BAAI/bge-small-en-v1.5)"]
    Ingest --> Lexical["BM25Okapi Index<br/>(Accent & SI-Normalized)"]

    User["Student Query"] --> Dense
    User --> Lexical
    User --> SymPy["SymPy Symbolic Solver<br/>(SI Units + Formula Cite)"]

    Dense -->|Top 25| RRF["Reciprocal Rank Fusion<br/>(Top 15 Candidates)"]
    Lexical -->|Top 25| RRF
    RRF --> Rerank["Cross-Encoder Reranker<br/>(MiniLM-L-6-v2 → Best 5)"]

    Rerank --> Gate{"Evidence Gate<br/>(Logit + Overlap)"}
    Gate -->|No Evidence| Refusal["Honest Refusal Fallback"]
    Gate -->|Grounded| Synth["Grounded Synthesizer<br/>(Offline or Gemini/OpenAI/Ollama)"]
    SymPy --> Synth

    Synth --> UI["Interactive Web Workbench<br/>Chat + Live PDF Page Highlighter + Circuit Lab"]
```

---

## 📊 Baseline vs. Improved Retrieval Results (15 Textbook Questions)

Evaluated on the exact same **15 electronics questions** across *DC Electrical Circuit Analysis* and *Semiconductor Devices* (counting a hit when the expected supporting PDF page appears in the Top-5 results):

| Metric | Baseline (`Vector-Only`: BGE + FAISS) | Improved (`Hybrid`: Vector + BM25 → RRF 15 → Rerank 5) | Delta |
| :--- | :---: | :---: | :---: |
| **Top-5 Hit Rate (Hit@5)** | **93.3%** (`14 / 15`) | **100.0%** (`15 / 15`) | **+6.7 pp** |
| **Mean Reciprocal Rank (MRR@5)** | **0.783** | **0.836** | **+0.053** |

### Per-Question Highlights

| ID | Topic | Expected Page(s) | Baseline (Vector-Only) | Improved (Hybrid + Rerank) |
| :--- | :--- | :--- | :---: | :---: |
| Q01 | Ohm's Law (`V = I × R`) | DC p. 79, 80, 82 | HIT @1 | HIT @1 |
| Q02 | Resistor Color Code | DC p. 54–56 | HIT @1 | HIT @1 |
| Q03 | Voltage Divider Rule | DC p. 82–85 | HIT @1 | HIT @1 |
| Q04 | KCL & Current Divider | DC p. 115–120 | HIT @1 | HIT @1 |
| Q05 | Superposition Theorem | DC p. 177–180 | HIT @2 | HIT @2 |
| Q06 | Thévenin's Theorem | DC p. 181–186 | HIT @1 | HIT @1 |
| Q07 | Norton's Theorem | DC p. 187–190 | HIT @1 | HIT @1 |
| Q08 | RC Transient & Time Constant | DC p. 275–279 | HIT @1 | HIT @2 |
| Q09 | Shockley Diode Equation | Semi p. 32–34 | HIT @1 | HIT @1 |
| Q10 | Three Diode Circuit Models | Semi p. 39–41 | HIT @2 | HIT @5 |
| Q11 | Zener Voltage Regulation | Semi p. 47–49, 78–80 | HIT @1 | HIT @1 |
| Q12 | **Early Voltage ($V_A$)** | Semi p. 97–98 | **MISS** | **HIT @1** |
| Q13 | **Class A Amplifier Load Line** | Semi p. 200, 204–209 | HIT @4 | **HIT @3** |
| Q14 | JFET Pinch-Off Voltage | Semi p. 267–270 | HIT @1 | HIT @1 |
| Q15 | **Maximum Power Transfer** | DC p. 188–190 | HIT @2 | **HIT @1** |

Re-run the benchmark anytime via CLI or in the **Eval Benchmark** tab:
```bash
python -m backend.evaluate
```

---

## 🚀 Setup Instructions

> **Note:** Per challenge rules, textbook PDFs are excluded from this repository via `.gitignore`. Place the challenge PDFs in the project root (or inside a `pdfs/` folder) before running ingestion.

### 1. Place Textbook PDFs
Ensure these files are in the project root or `pdfs/`:
- `Fiore_DC_Electrical_Circuit_Analysis.pdf`
- `Fiore_Semiconductor_Devices.pdf`
- `Electronics_Reference_Pack.pdf` *(optional)*

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Ingest PDFs & Build Vector + BM25 Indices
```bash
python -m backend.ingest
```
This creates `data/chunks.jsonl` (with `doc_title`, `section`, `page`, and `chunk_type` metadata), `data/faiss.index`, and `data/bm25.pkl`.

### 4. Run the Web Application
```bash
python run.py
```
Open **http://127.0.0.1:8000** in your browser.

*(Optional)* To enable LLM synthesis with Gemini or OpenAI instead of the built-in offline grounded mode, either enter your API key in the UI's **Offline + SymPy** settings button or set `GEMINI_API_KEY` / `OPENAI_API_KEY` in a `.env` file.

---

## 📁 Project Structure

```text
├── backend/
│   ├── app.py            # FastAPI server, PDF page image renderer & API routes
│   ├── ingest.py         # PyMuPDF section-aware chunking, BGE FAISS & BM25 indexing
│   ├── retriever.py      # Vector-only baseline + Hybrid RRF (Top-15) & Cross-Encoder (Top-5)
│   ├── calculator.py     # SymPy symbolic/numerical solver + interactive Circuit Lab
│   ├── synthesizer.py    # Grounded offline synthesizer + optional Gemini/OpenAI/Groq/Ollama
│   └── evaluate.py       # 15-question Hit@5 & MRR@5 evaluation harness
├── frontend/
│   ├── index.html        # Single-page workbench UI (Tutor, Circuit Lab, Eval, Quiz)
│   ├── styles.css        # Oscilloscope dark/light theme styling
│   └── app.js            # Interactive schematics, KaTeX, PDF inspector & Pipeline X-Ray
├── eval/
│   └── benchmark_results.json
├── run.py                # One-command launcher
├── requirements.txt
└── .gitignore            # Excludes *.pdf, .venv/, and generated data/
```
