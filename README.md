# AI-Powered Research Survey Pipeline

## Overview

This project implements a full **Retrieval-Augmented Generation (RAG) pipeline** that processes a corpus of 10 research papers (P1–P10) to automatically generate a structured mini-survey. The pipeline follows a two-stage approach:

1. **Evidence Collection (Local LLM):** Each paper is summarized using a local open-source model (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`) that retrieves relevant chunks from FAISS embeddings and generates initial answers grounded strictly in the source text.

2. **Evaluation & Refinement (LLM-as-a-Judge):** Every response from the local model is evaluated by **Google Gemini 2.5 Flash** acting as an LLM-as-a-Judge. Gemini either confirms the answer as "PERFECT" or provides a corrected, refined version. This ensures high-quality, hallucination-free outputs.

All evidence and evaluation data are logged as structured JSON files. The generated artifacts include a **literature summary**, **key claims table**, **future research directions**, a **reflection against a comparison survey**, and **formatted references**.

---

## Supported Mode

- **Replay Mode** — All generated artifacts (`literature_summary.json`, `key_claims.json`, `future_directions.json`, `reflection.json`, `references.json`) are pre-generated and included.
- **Online Mode** — Endpoints can be called live with a Gemini API key to regenerate all artifacts.

## External Services

| Service | Purpose |
|---------|---------|
| **Google Gemini 2.5 Flash** (API) | LLM-as-a-Judge evaluation, literature synthesis, claim extraction, future directions, reflection, reference extraction |

## Cache Files

- `query_log.json` — Full evidence + evaluation log from all `/ask` calls
- `literature_summary.json` — Generated literature summary
- `key_claims.json` — Extracted key claims (C1–C10)
- `future_directions.json` — Future research directions
- `reflection.json` — Reflection vs comparison survey
- `references.json` — Formatted bibliographic references

---

## Exact Commands to Reproduce All Artifacts

```bash
# 1. Start the server
uvicorn main:app --port 8000

# 2. Create embeddings from the 10 papers
curl http://127.0.0.1:8000/createEmbeddings

# 3. Summarize each paper (repeat for each paper with appropriate prompts)
#    This populates query_log.json with evidence + evaluation
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the key contributions, methods, and findings of this paper."}'

# 4. Generate the literature summary (700-800 words, 3 thematic groups)
curl http://127.0.0.1:8000/LiteratureSummary

# 5. Extract key claims (C1-C10, one per paper)
curl http://127.0.0.1:8000/KeyClaims

# 6. Generate future research directions (5 directions)
curl http://127.0.0.1:8000/Future

# 7. Generate reflection vs comparison survey S1
curl http://127.0.0.1:8000/Reflection

# 8. Extract formatted references (P1-P10 + S1)
curl http://127.0.0.1:8000/References
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| **API Framework** | FastAPI + Uvicorn |
| **PDF Parsing** | LangChain `PyPDFDirectoryLoader` |
| **Text Chunking** | `RecursiveCharacterTextSplitter` (1000 chars, 200 overlap) |
| **Embeddings** | `all-MiniLM-L6-v2` (HuggingFace, runs 100% locally) |
| **Vector Store** | FAISS (local `.faiss` index) |
| **Local LLM** | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (CPU, greedy decoding) |
| **Judge / Synthesis LLM** | Google Gemini 2.5 Flash (API) |
| **Logging** | Structured JSON files |

---

## Project Structure

```
Final Exam/
├── Papers/                      # 10 corpus papers (P1.pdf – P10.pdf)
├── Surveys/                     # Comparison survey(s) for reflection
│   └── S1.pdf
├── Embeddings/                  # Auto-generated FAISS vector store
│   ├── index.faiss
│   └── index.pkl
├── main.py                      # FastAPI application (all endpoints)
├── requirements.txt             # Python dependencies
├── prompts.md                   # Documentation of all prompts used
├── .env                         # Gemini API key (not committed)
│
├── query_log.json               # Evidence + evaluation log from /ask
├── literature_summary.json      # Generated literature summary
├── key_claims.json              # Extracted key claims (C1-C10)
├── future_directions.json       # Future research directions
├── reflection.json              # Reflection vs comparison survey
├── references.json              # Formatted bibliographic references
└── README.md                    # This file
```

---

## Setup & Installation

### Step 1: Navigate to the Project Directory

```bash
cd "/Users/prithirajbhuyan/Documents/Spring 2026/AI Model Dev/Final Exam"
```

### Step 2: Create a Virtual Environment (recommended)

```bash
python3 -m venv exam-env
source exam-env/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

Dependencies include:
```
fastapi, uvicorn, langchain, langchain-community, langchain-huggingface,
faiss-cpu, pypdf, sentence-transformers, transformers, torch, accelerate,
google-genai, python-dotenv
```

### Step 4: Add Your Gemini API Key

```bash
echo 'GEMINI_API_KEY="your_google_gemini_api_key_here"' > .env
```

> Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

### Step 5: Add Your PDF Papers

Place 10 research papers (named `P1.pdf` through `P10.pdf`) into the `Papers/` directory, and your comparison survey (`S1.pdf`) into `Surveys/`.

---

## Running the Application

```bash
uvicorn main:app --port 8000
```

Verify it's running:

```bash
curl http://127.0.0.1:8000/
# Expected: {"status": "PDF Embedding API is running."}
```

---

## API Endpoints

### 1. `GET /createEmbeddings` — Build the Vector Store

Reads all PDFs from `Papers/`, chunks the text, generates embeddings using the local `all-MiniLM-L6-v2` model, and stores them as a FAISS index in `Embeddings/`.

**Must be called before any other endpoint.**

```bash
curl http://127.0.0.1:8000/createEmbeddings
```

---

### 2. `POST /ask` — Ask a Question (Evidence Collection + Evaluation)

This is the core evidence collection endpoint. It follows a two-stage pipeline:

**Stage 1 — Local LLM (Evidence Collection):**
1. Retrieves the top 10 most relevant chunks from the FAISS index.
2. Gathers context from all relevant source documents.
3. Generates an initial answer using TinyLlama (local, no API key needed).

**Stage 2 — Gemini Judge (Evaluation & Refinement):**
4. Sends the initial answer, context, and original query to Gemini 2.5 Flash.
5. Gemini evaluates accuracy and either confirms as "PERFECT" or generates a refined answer.
6. Logs the full pipeline trace (thinking steps, initial answer, judge evaluation, final answer, sources) to `query_log.json`.

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the key contributions of this paper."}'
```

**Response:**
```json
{
  "answer": "The refined or confirmed answer...",
  "sources": ["P1.pdf", "P3.pdf"]
}
```

---

### 3. `GET /LiteratureSummary` — Generate Literature Summary

Reads all paper summaries from `query_log.json` and uses Gemini to synthesize a **700–800 word** thematic literature summary.

**Requirements enforced:**
- Exactly **3 thematic groups** that cut across multiple papers
- Each paragraph opens with a claim, cites ≥2 papers using `[P#]`, closes with a tension
- No one-paragraph-per-paper structure
- Accurate `[P#]` citations (only cites papers that discuss the specific finding)
- If initial output exceeds 800 words, Gemini re-condenses it

```bash
curl http://127.0.0.1:8000/LiteratureSummary
```

**Output:** `literature_summary.json`

---

### 4. `GET /KeyClaims` — Extract Key Claims Table

Extracts exactly **10 precise, falsifiable claims** (C1–C10), one from each paper.

**Quality rules enforced:**
- Each claim must name a specific method, result, number, or comparison
- Weak/vague claims are penalized (e.g., "X improves performance")
- Strong claims include benchmarks, metrics, and mechanisms
- Citations are accurate — only assigned to papers that contain the evidence

```bash
curl http://127.0.0.1:8000/KeyClaims
```

**Output:** `key_claims.json`

```json
{
  "claims": [
    {
      "claim_id": "C1",
      "claim_text": "ReAct reduces hallucination on HotpotQA...",
      "paper_ids_used": ["P6"]
    }
  ],
  "total_claims": 10,
  "paper_references": {"P1": "P1.pdf", ...}
}
```

---

### 5. `GET /Future` — Generate Future Research Directions

Proposes **5 concrete, testable future research directions** grounded in the corpus. Uses BOTH paper summaries AND raw FAISS embedding chunks (retrieved via 5 research-oriented queries) for maximum context.

**Each direction includes:**
- **Gap:** Specific limitation citing [P#] papers (1-2 sentences)
- **Approach:** Concrete method/system naming specific techniques (2-3 sentences)
- **Evaluation:** Specific benchmark, metric, or experimental design (1-2 sentences)

```bash
curl http://127.0.0.1:8000/Future
```

**Output:** `future_directions.json`

---

### 6. `GET /Reflection` — Reflection vs Comparison Survey

Compares the generated mini-survey against a published comparison survey (`Surveys/S1.pdf`) and produces a **400–600 word** critical reflection.

**Required subheadings (exactly 4):**
1. **What the survey covers that we did not** — topics [S1] addresses that our corpus omits
2. **What we cover that the survey underplays** — insights from [P#] that [S1] misses
3. **One evaluation weakness common to both** — shared limitation
4. **One concrete improvement you would make next** — highest-value change

If initial output exceeds 650 words, Gemini re-condenses it.

```bash
curl http://127.0.0.1:8000/Reflection
```

**Output:** `reflection.json`

---

### 7. `GET /References` — Extract Formatted References

Extracts bibliographic references from the first 2 pages of each corpus paper (P1–P10) and the comparison survey (S1).

**Format:** `Author(s), "Title," arXiv:ID / Venue, Year.`

```bash
curl http://127.0.0.1:8000/References
```

**Output:** `references.json`

```json
{
  "references": [
    {"id": "P1", "reference": "Xi, Z. et al., \"The Rise and Potential of Large Language Model Based Agents: A Survey,\" arXiv:2309.07864, 2023."},
    {"id": "S1", "reference": "..."}
  ],
  "total_references": 11
}
```

---

## How It Works (Detailed Pipeline)

### Phase 1: Embedding Creation (`GET /createEmbeddings`)

1. **PDF Loading** — `PyPDFDirectoryLoader` reads every PDF in `Papers/`, treating each page as a separate document.
2. **Text Chunking** — `RecursiveCharacterTextSplitter` splits documents into 1000-character chunks with 200-character overlap.
3. **Embedding Generation** — `all-MiniLM-L6-v2` converts each chunk into a 384-dimensional vector (runs locally, no API key).
4. **FAISS Indexing** — All embeddings are stored as `index.faiss` and `index.pkl` in `Embeddings/`.

### Phase 2: Evidence Collection & Evaluation (`POST /ask`)

1. **Semantic Search** — Query is embedded and matched against FAISS. Top 10 chunks retrieved.
2. **Multi-Document Context** — Context is gathered from ALL relevant documents, not just the top one.
3. **Local LLM Generation** — TinyLlama generates an initial answer using greedy decoding, strictly from context.
4. **LLM-as-a-Judge** — Gemini 2.5 Flash evaluates the answer. If not "PERFECT", it generates a corrected response.
5. **Structured Logging** — Full pipeline trace logged to `query_log.json`.

### Phase 3: Survey Generation (GET endpoints)

Each endpoint reads from `query_log.json` and/or the FAISS embeddings, constructs a carefully engineered prompt, and calls Gemini to generate the output. All prompts enforce strict formatting, citation accuracy, and word count limits. Detailed prompt documentation is in `prompts.md`.

---

## Query Log Format (`query_log.json`)

Every call to `POST /ask` appends a detailed log entry:

```json
{
  "id": "unique-uuid",
  "timestamp": "2026-02-27T04:24:55.242631+00:00",
  "question": "User's question",
  "local_llm": {
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "thinking_process": ["Step 1: ...", "Step 2: ..."],
    "initial_answer": "Local LLM's answer..."
  },
  "sources": ["P1.pdf", "P3.pdf"],
  "gemini_judge": {
    "model": "gemini-2.5-flash",
    "thinking_process": ["Step 1: ...", "Step 2: ..."],
    "final_answer": "Refined or confirmed answer..."
  }
}
```

---

## Notes

- **First request is slow** — TinyLlama model weights (~2.2 GB) are downloaded on first run. Subsequent requests reuse the cached model.
- **No API key needed for embeddings or local LLM** — Only Gemini steps require an API key. If not set, the pipeline gracefully falls back to the local LLM's answer.
- **Apple Silicon** — The local LLM runs on CPU to avoid known float16 issues on Apple MPS.
- **All prompts are documented** — See `prompts.md` for the full prompt catalog with descriptions, variables, and expected outputs.
