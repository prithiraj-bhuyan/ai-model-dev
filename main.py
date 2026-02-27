import os
import json
import uuid
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from google import genai
import torch
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="PDF Embedding API")

# --- Query Log ---
QUERY_LOG_FILE = "query_log.json"


def _append_to_query_log(entry: dict):
    """Append a single query log entry to the JSON log file."""
    log_data = []
    if os.path.exists(QUERY_LOG_FILE):
        try:
            with open(QUERY_LOG_FILE, "r") as f:
                log_data = json.load(f)
        except (json.JSONDecodeError, IOError):
            log_data = []
    log_data.append(entry)
    with open(QUERY_LOG_FILE, "w") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)


class QueryRequest(BaseModel):
    query: str


PAPERS_DIR = "Papers"
EMBEDDINGS_DIR = "Embeddings"


@app.get("/createEmbeddings")
async def create_embeddings():
    if not os.path.exists(PAPERS_DIR):
        raise HTTPException(status_code=404, detail=f"Directory '{PAPERS_DIR}' not found.")

    pdf_files = [f for f in os.listdir(PAPERS_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        raise HTTPException(status_code=400, detail=f"No PDF files found in '{PAPERS_DIR}'.")

    try:
        loader = PyPDFDirectoryLoader(PAPERS_DIR)
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, length_function=len
        )
        chunks = text_splitter.split_documents(documents)

        if not chunks:
            raise HTTPException(status_code=400, detail="Failed to extract text chunks from the PDFs.")

        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)

        if not os.path.exists(EMBEDDINGS_DIR):
            os.makedirs(EMBEDDINGS_DIR)

        vectorstore.save_local(EMBEDDINGS_DIR)

        return {
            "message": "Embeddings created successfully.",
            "files_processed": len(pdf_files),
            "pages_processed": len(documents),
            "chunks_created": len(chunks),
            "output_directory": EMBEDDINGS_DIR,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


@app.get("/")
async def root():
    return {"status": "PDF Embedding API is running."}


@app.post("/ask")
async def ask_question(request: QueryRequest):
    if not os.path.exists(EMBEDDINGS_DIR):
        raise HTTPException(
            status_code=400,
            detail="Embeddings not found. Please run /createEmbeddings first.",
        )

    query_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    try:
        # Step 1: Load FAISS vector store
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.load_local(
            EMBEDDINGS_DIR, embeddings, allow_dangerous_deserialization=True
        )

        # Step 2: Retrieve relevant chunks
        retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
        docs = retriever.invoke(request.query)

        if not docs:
            return {
                "answer": "I could not find any relevant information.",
                "sources": [],
            }

        # Step 3: Collect context from ALL relevant documents
        context_parts = []
        seen_sources = []  # Ordered list of unique source files (by first appearance / relevance)
        for d in docs:
            source_file = d.metadata.get("source", "Unknown Document")
            source_name = os.path.basename(source_file)
            if source_name not in seen_sources:
                seen_sources.append(source_name)
            context_parts.append(d.page_content)

        context = "\n\n---\n\n".join(context_parts)
        if len(context) > 5000:
            context = context[:5000] + "\n\n...[Context Filtered for Length]..."

        # --- Local LLM Thinking Process ---
        local_llm_steps = [
            f"Step 1: Loaded FAISS vector store from '{EMBEDDINGS_DIR}'.",
            "Step 2: Retrieved top 10 chunks via semantic search for the query.",
            f"Step 3: Collected context from {len(context_parts)} chunks across {len(seen_sources)} relevant document(s): {seen_sources}.",
            "Step 4: Loaded local LLM model TinyLlama/TinyLlama-1.1B-Chat-v1.0 on CPU.",
            "Step 5: Constructed system + user prompt with retrieved context.",
            "Step 6: Generated initial answer using greedy decoding (do_sample=False).",
        ]

        # Step 4: Initialize Local LLM
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        llm_model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.float32, low_cpu_mem_usage=True
        )
        device = "cpu"
        llm_model.to(device)

        pipe = pipeline(
            "text-generation",
            model=llm_model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            do_sample=False,
            device=device,
        )
        llm = HuggingFacePipeline(pipeline=pipe)

        # Step 5: Construct the local LLM prompt
        sys_msg = (
            "You are a helpful research assistant. Answer the user's question "
            "using ONLY the provided context. If the context does not contain "
            "the answer, say 'I cannot answer this based on the provided "
            "documents.' Do not hallucinate."
        )
        prompt = f"<|system|>\n{sys_msg}</s>\n<|user|>\nContext: {context}\n\nQuestion: {request.query}</s>\n<|assistant|>\n"

        # Step 6: Generate Initial Answer
        result = llm.invoke(prompt)
        initial_answer = result.split("<|assistant|>\n")[-1].strip()

        # ---- Step 7: LLM-as-a-Judge Refinement (Gemini) ----
        final_answer = initial_answer
        judge_thinking_steps = []
        judge_raw_response = ""
        api_key = os.getenv("GEMINI_API_KEY")

        if api_key:
            try:
                client = genai.Client(api_key=api_key)

                judge_prompt = (
                    "You are an expert evaluator. I will provide you with a User Query, "
                    "some Context documents, and an Initial Answer generated by a smaller AI model.\n\n"
                    "Your task is to review the Initial Answer. Does it accurately and "
                    "comprehensively answer the query using ONLY the provided context?\n"
                    "If the initial answer is good, accurate, and faithful to the context, "
                    "reply only with the word: PERFECT.\n"
                    "If the initial answer is flawed, hallucinated, irrelevant, or misses key "
                    "details from the context, generate a better, complete, and corrected answer "
                    "using ONLY the context. Do not include introductory or concluding remarks, "
                    "just output the corrected answer.\n\n"
                    f"User Query: {request.query}\n\n"
                    f"Context: {context}\n\n"
                    f"Initial Answer: {initial_answer}"
                )

                judge_thinking_steps = [
                    "Step 1: Received initial answer from local TinyLlama model.",
                    "Step 2: Constructed evaluation prompt with original query, retrieved context, and initial answer.",
                    "Step 3: Sent evaluation prompt to Gemini 2.5 Flash for judging.",
                    "Step 4: Parsed Gemini response to determine if initial answer is PERFECT or needs refinement.",
                ]

                judge_response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=judge_prompt,
                )

                judge_raw_response = judge_response.text.strip()

                # Normalize: strip punctuation and compare case-insensitively
                # Gemini may respond "PERFECT", "PERFECT.", "Perfect", etc.
                normalized_judge = judge_raw_response.strip(".!,").strip().upper()

                if normalized_judge == "PERFECT" or judge_raw_response == "":
                    # Gemini confirmed the initial answer is good — keep it
                    final_answer = initial_answer
                    judge_thinking_steps.append(
                        "Step 5: Initial answer was judged as PERFECT. No refinement needed."
                    )
                else:
                    # Gemini provided a corrected/refined answer
                    final_answer = judge_raw_response
                    judge_thinking_steps.append(
                        "Step 5: Initial answer was NOT perfect. Gemini provided a refined answer."
                    )

            except Exception as e:
                judge_thinking_steps.append(f"Error: Gemini judge failed - {e}. Falling back to initial answer.")
                print(f"Warning: Gemini judge evaluation failed. Error: {e}")
        else:
            judge_thinking_steps = ["Skipped: GEMINI_API_KEY not found in environment."]
            print("Warning: GEMINI_API_KEY not found. Skipping LLM Judge refinement.")

        # ---- Step 8: Log the query to query_log.json ----
        log_entry = {
            "id": query_id,
            "timestamp": timestamp,
            "question": request.query,
            "local_llm": {
                "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "thinking_process": local_llm_steps,
                "initial_answer": initial_answer,
            },
            "sources": seen_sources,
            "gemini_judge": {
                "model": "gemini-2.5-flash",
                "thinking_process": judge_thinking_steps,
                "final_answer": final_answer,
            },
        }

        _append_to_query_log(log_entry)

        return {
            "answer": final_answer,
            "sources": seen_sources,
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred during inference: {str(e)}",
        )


@app.get("/LiteratureSummary")
async def literature_summary():
    """
    Reads paper summaries from query_log.json and uses Gemini to generate
    a 700-800 word thematic literature summary organized into exactly three
    cross-paper thematic groups.
    """
    # 1. Validate prerequisites
    if not os.path.exists(QUERY_LOG_FILE):
        raise HTTPException(
            status_code=400,
            detail="query_log.json not found. Please use /ask to summarize your papers first.",
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY not found in environment. This endpoint requires Gemini.",
        )

    try:
        with open(QUERY_LOG_FILE, "r") as f:
            log_data = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        raise HTTPException(status_code=500, detail=f"Failed to read query_log.json: {str(e)}")

    if not log_data:
        raise HTTPException(status_code=400, detail="query_log.json is empty. No summaries found.")

    # 2. Extract unique paper summaries from the log
    #    Derive P# label from the filename itself (e.g. P8.pdf -> P8)
    import re
    paper_label_map = {}   # source_name -> "P1", "P8", etc.
    paper_summaries = {}   # "P1" -> {"source": ..., "summary": ...}
    fallback_counter = 1   # Only used if filename doesn't match P#.pdf pattern

    for entry in log_data:
        # Get the final answer (best available summary)
        summary = entry.get("gemini_judge", {}).get("final_answer", "")
        if not summary:
            summary = entry.get("local_llm", {}).get("initial_answer", "")
        if not summary:
            continue

        # Get source(s) — could be a list or a single string
        sources = entry.get("sources", [])
        if isinstance(sources, str):
            sources = [sources]
        # Also check the old "source" key for backward compatibility
        if not sources:
            old_source = entry.get("source", "")
            if old_source:
                sources = [old_source]

        question = entry.get("question", "")

        for src in sources:
            if src not in paper_label_map:
                # Try to extract paper number from filename (e.g. P8.pdf -> P8)
                basename = os.path.basename(src)
                match = re.match(r'^[Pp](\d+)', basename)
                if match:
                    label = f"P{match.group(1)}"
                else:
                    # Fallback for non-P#.pdf filenames
                    label = f"Paper{fallback_counter}"
                    fallback_counter += 1

                paper_label_map[src] = label
                paper_summaries[label] = {
                    "source": basename,
                    "question": question,
                    "summary": summary,
                }
            else:
                # Append additional summary content for the same paper
                existing = paper_summaries[paper_label_map[src]]
                existing["summary"] += "\n\n" + summary

    if not paper_summaries:
        raise HTTPException(
            status_code=400,
            detail="No paper summaries could be extracted from query_log.json.",
        )

    # 3. Build the corpus block for the prompt
    corpus_lines = []
    for label in sorted(paper_summaries.keys(), key=lambda x: int(x[1:])):
        info = paper_summaries[label]
        corpus_lines.append(f"[{label}] {info['source']}\n{info['summary']}")

    corpus_text = "\n\n---\n\n".join(corpus_lines)

    paper_count = len(paper_summaries)

    # 4. Build the Gemini prompt
    gemini_prompt = f"""You are an expert academic writer. Below are summaries of {paper_count} research papers from a corpus, each labeled with a tag like [P1], [P2], etc.

Your task: Write a literature summary that synthesizes these papers into EXACTLY THREE thematic groups that cut across multiple papers.

WORD COUNT REQUIREMENT (CRITICAL):
- You MUST write between 700 and 800 words. Do NOT exceed 800 words under any circumstances.
- Count your words carefully. If your draft exceeds 800 words, revise it down before outputting.

STRICT RULES:
1. Do NOT write one paragraph per paper. Group papers by intellectual themes.
2. Each thematic paragraph MUST:
   - Open with a claim about what the papers in this group collectively show.
   - Cite at least two corpus papers using [P#] notation with specific evidence from the summaries.
   - Close with a tension, limitation, or open question this theme raises.
3. Every paragraph must contain at least one [P#] citation.
4. Do NOT copy abstract language verbatim — interpret and synthesize.
5. The output must be EXACTLY three thematic paragraphs (plus an optional one-sentence introduction).
6. HARD LIMIT: 700-800 words. Not 801, not 850. Maximum 800 words.
7. Do NOT include a word count, meta-commentary, or any text like "Word Count: X words" in your output. Output ONLY the literature summary text.

CITATION ACCURACY (CRITICAL):
- Cite a paper [P#] ONLY when the specific claim you are making comes directly from that paper's summary above.
- Do NOT lump multiple paper tags onto a single finding. If Toolformer is discussed only in [P5], cite ONLY [P5] — not [P1, P3, P4, P5, P9].
- Each citation must be traceable: a reader should be able to check the summary for that [P#] and find the evidence you are citing.
- It is fine to cite 2-3 papers together ONLY when those papers genuinely share the same finding or approach.
- When mentioning a specific system, method, or result, cite ONLY the paper(s) that actually describe it.

Good thematic groupings reflect intellectual patterns, for example:
- How LLMs are taught to use tools and act in environments
- How domain knowledge is encoded — via pretraining vs RAG vs tool suites
- How autonomy is evaluated and where current agents fall short

PAPER CORPUS:

{corpus_text}

Now write the 700-800 word thematic literature summary:"""

    # 5. Call Gemini
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=gemini_prompt,
        )
        literature_summary_text = response.text.strip()

        # Clean up: remove any meta-lines Gemini may append (e.g. "Word Count: 799 words.")
        import re as re_clean
        literature_summary_text = re_clean.sub(
            r'\n*\s*[Ww]ord [Cc]ount:?.*$', '', literature_summary_text
        ).strip()

        # If over 800 words, ask Gemini to condense it properly (no dumb truncation)
        word_count_check = len(literature_summary_text.split())
        if word_count_check > 800:
            condense_prompt = (
                f"The following literature summary is {word_count_check} words long. "
                "It must be between 700 and 800 words. Condense it to exactly 700-800 words "
                "while preserving ALL [P#] citations, the three-theme structure, and the "
                "closing tension/limitation for each paragraph. Do NOT add any meta-commentary "
                "or word count. Output ONLY the condensed summary.\n\n"
                f"{literature_summary_text}"
            )
            condense_response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=condense_prompt,
            )
            literature_summary_text = condense_response.text.strip()
            literature_summary_text = re_clean.sub(
                r'\n*\s*[Ww]ord [Cc]ount:?.*$', '', literature_summary_text
            ).strip()
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini API call failed: {str(e)}",
        )

    # 6. Build the paper reference table
    paper_reference = {
        label: info["source"]
        for label, info in sorted(paper_summaries.items(), key=lambda x: int(x[0][1:]))
    }

    word_count = len(literature_summary_text.split())

    result = {
        "literature_summary": literature_summary_text,
        "word_count": word_count,
        "papers_used": paper_count,
        "paper_references": paper_reference,
    }

    # 7. Write to literature_summary.json (overwrite each time)
    with open("literature_summary.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


@app.get("/KeyClaims")
async def key_claims():
    """
    Reads paper summaries from query_log.json and uses Gemini to extract
    exactly 10 precise, falsifiable key claims (C1-C10), one per paper.
    Each claim names a method, result, number, or comparison and cites
    the correct paper(s).
    """
    import re

    # 1. Validate prerequisites
    if not os.path.exists(QUERY_LOG_FILE):
        raise HTTPException(
            status_code=400,
            detail="query_log.json not found. Please use /ask to summarize your papers first.",
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY not found in environment. This endpoint requires Gemini.",
        )

    try:
        with open(QUERY_LOG_FILE, "r") as f:
            log_data = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        raise HTTPException(status_code=500, detail=f"Failed to read query_log.json: {str(e)}")

    if not log_data:
        raise HTTPException(status_code=400, detail="query_log.json is empty. No summaries found.")

    # 2. Extract unique paper summaries (same logic as /LiteratureSummary)
    paper_label_map = {}
    paper_summaries = {}
    fallback_counter = 1

    for entry in log_data:
        summary = entry.get("gemini_judge", {}).get("final_answer", "")
        if not summary:
            summary = entry.get("local_llm", {}).get("initial_answer", "")
        if not summary:
            continue

        sources = entry.get("sources", [])
        if isinstance(sources, str):
            sources = [sources]
        if not sources:
            old_source = entry.get("source", "")
            if old_source:
                sources = [old_source]

        question = entry.get("question", "")

        for src in sources:
            if src not in paper_label_map:
                basename = os.path.basename(src)
                match = re.match(r'^[Pp](\d+)', basename)
                if match:
                    label = f"P{match.group(1)}"
                else:
                    label = f"Paper{fallback_counter}"
                    fallback_counter += 1

                paper_label_map[src] = label
                paper_summaries[label] = {
                    "source": basename,
                    "question": question,
                    "summary": summary,
                }
            else:
                existing = paper_summaries[paper_label_map[src]]
                existing["summary"] += "\n\n" + summary

    if not paper_summaries:
        raise HTTPException(
            status_code=400,
            detail="No paper summaries could be extracted from query_log.json.",
        )

    # 3. Build the corpus block
    corpus_lines = []
    for label in sorted(paper_summaries.keys(), key=lambda x: int(x[1:])):
        info = paper_summaries[label]
        corpus_lines.append(f"[{label}] {info['source']}\n{info['summary']}")

    corpus_text = "\n\n---\n\n".join(corpus_lines)
    paper_count = len(paper_summaries)

    # 4. Build the Gemini prompt for key claims extraction
    gemini_prompt = f"""You are an expert academic researcher. Below are summaries of {paper_count} research papers from a corpus, each labeled [P1], [P2], etc.

Your task: Extract EXACTLY 10 key claims (C1 through C10), one from each paper. Each claim must be precise, specific, and falsifiable.

OUTPUT FORMAT (CRITICAL):
You MUST output ONLY a valid JSON array with exactly 10 objects. No markdown, no code fences, no explanation.
Each object must have exactly these three fields:
- "claim_id": "C1" through "C10"
- "claim_text": A single sentence that is specific and falsifiable
- "paper_ids_used": An array of paper IDs like ["P1"] or ["P3", "P7"]

Example of the EXACT format you must output:
[
  {{"claim_id": "C1", "claim_text": "ReAct reduces hallucination on HotpotQA compared to chain-of-thought-only baselines by interleaving reasoning traces with Wikipedia lookups [P6].", "paper_ids_used": ["P6"]}},
  {{"claim_id": "C2", "claim_text": "...", "paper_ids_used": ["P3"]}}
]

CLAIM QUALITY RULES:
1. Each claim MUST be ONE specific sentence that names a method, result, number, or comparison.
2. WEAK claims lose points. Avoid vague statements like "X improves performance" or "Y is a large model."
3. STRONG claims include specific benchmarks, metrics, comparisons, or mechanisms. Examples:
   - WEAK: "Galactica is a large language model for science."
   - STRONG: "Galactica outperforms GPT-3 on MMLU science benchmarks after pretraining on 48M curated scientific documents with domain-specific tokenization for equations and SMILES strings [P9]."
   - WEAK: "MLGym evaluates AI research agents."
   - STRONG: "MLGym shows that frontier models (GPT-4o, Claude-3.5-Sonnet, o1-preview) improve over baselines on 13 open-ended tasks only through hyperparameter search, not by generating novel algorithms or architectures [P8]."
4. Each claim must cite ONLY the paper(s) that actually contain the evidence.
5. Exactly 10 claims, one primarily from each paper. A claim may cite multiple papers ONLY if they share the same specific finding.

CITATION ACCURACY:
- Cite a paper [P#] ONLY when the claim comes from that paper's summary.
- Do NOT assign citations to papers that don't discuss the specific finding.

PAPER CORPUS:

{corpus_text}

Output ONLY the JSON array with exactly 10 claims:"""

    # 5. Call Gemini
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=gemini_prompt,
        )
        raw_response = response.text.strip()

        # Clean up: remove markdown code fences if Gemini wraps the JSON
        if raw_response.startswith("```"):
            # Remove opening fence (e.g. ```json)
            raw_response = raw_response.split("\n", 1)[1] if "\n" in raw_response else raw_response[3:]
        if raw_response.endswith("```"):
            raw_response = raw_response[:-3].strip()

        claims = json.loads(raw_response)

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini returned invalid JSON. Raw response: {raw_response[:500]}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini API call failed: {str(e)}",
        )

    # 6. Build paper reference table
    paper_reference = {
        label: info["source"]
        for label, info in sorted(paper_summaries.items(), key=lambda x: int(x[0][1:]))
    }

    result = {
        "claims": claims,
        "total_claims": len(claims),
        "paper_references": paper_reference,
    }

    # 7. Write to key_claims.json (overwrite each time)
    with open("key_claims.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


@app.get("/Future")
async def future_directions():
    """
    Proposes 4-6 concrete, testable future research directions grounded in
    the paper corpus. Uses FAISS embeddings for rich context and paper
    summaries from query_log.json for broad understanding.
    """
    import re

    # 1. Validate prerequisites
    if not os.path.exists(EMBEDDINGS_DIR):
        raise HTTPException(
            status_code=400,
            detail="Embeddings not found. Please run /createEmbeddings first.",
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY not found in environment. This endpoint requires Gemini.",
        )

    # 2. Load FAISS and retrieve broad chunks across all papers
    try:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.load_local(
            EMBEDDINGS_DIR, embeddings, allow_dangerous_deserialization=True
        )

        # Use multiple research-oriented queries to retrieve diverse chunks
        research_queries = [
            "limitations and future work",
            "open problems and challenges",
            "evaluation benchmarks and metrics",
            "novel methods and approaches",
            "gaps in current research",
        ]

        all_chunks = []
        seen_content = set()
        for query in research_queries:
            retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
            docs = retriever.invoke(query)
            for d in docs:
                content_hash = hash(d.page_content[:200])
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    source = os.path.basename(d.metadata.get("source", "Unknown"))
                    all_chunks.append({"content": d.page_content, "source": source})

        # Build embedding context
        embedding_context_parts = []
        for chunk in all_chunks[:40]:  # Cap at 40 unique chunks
            embedding_context_parts.append(
                f"[Source: {chunk['source']}]\n{chunk['content']}"
            )
        embedding_context = "\n\n---\n\n".join(embedding_context_parts)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load embeddings: {str(e)}",
        )

    # 3. Also load paper summaries from query_log.json for broader overview
    paper_summaries_text = ""
    paper_label_map = {}
    if os.path.exists(QUERY_LOG_FILE):
        try:
            with open(QUERY_LOG_FILE, "r") as f:
                log_data = json.load(f)

            paper_summaries = {}
            fallback_counter = 1

            for entry in log_data:
                summary = entry.get("gemini_judge", {}).get("final_answer", "")
                if not summary:
                    summary = entry.get("local_llm", {}).get("initial_answer", "")
                if not summary:
                    continue

                sources = entry.get("sources", [])
                if isinstance(sources, str):
                    sources = [sources]
                if not sources:
                    old_source = entry.get("source", "")
                    if old_source:
                        sources = [old_source]

                for src in sources:
                    if src not in paper_label_map:
                        basename = os.path.basename(src)
                        match = re.match(r'^[Pp](\d+)', basename)
                        if match:
                            label = f"P{match.group(1)}"
                        else:
                            label = f"Paper{fallback_counter}"
                            fallback_counter += 1

                        paper_label_map[src] = label
                        paper_summaries[label] = {
                            "source": basename,
                            "summary": summary,
                        }
                    else:
                        existing = paper_summaries[paper_label_map[src]]
                        existing["summary"] += "\n\n" + summary

            summary_lines = []
            for label in sorted(paper_summaries.keys(), key=lambda x: int(x[1:])):
                info = paper_summaries[label]
                summary_lines.append(f"[{label}] {info['source']}\n{info['summary']}")

            paper_summaries_text = "\n\n---\n\n".join(summary_lines)

        except (json.JSONDecodeError, IOError):
            paper_summaries_text = ""

    # 4. Build paper reference table
    paper_reference = {}
    for src, label in paper_label_map.items():
        paper_reference[label] = os.path.basename(src)
    paper_reference = dict(sorted(paper_reference.items(), key=lambda x: int(x[0][1:])))

    # 5. Build the Gemini prompt
    gemini_prompt = f"""You are a visionary AI researcher tasked with proposing concrete, testable future research directions based on a corpus of {len(paper_reference)} research papers.

You have two sources of information:
1. PAPER SUMMARIES — high-level overviews of each paper labeled [P1], [P2], etc.
2. DETAILED EXCERPTS — raw text chunks from the papers for deeper understanding.

Your task: Propose EXACTLY 5 future research directions. Each must be genuinely novel — do NOT rehash what a corpus paper already does. Instead, EXTEND the ideas.

OUTPUT FORMAT (CRITICAL):
You MUST output ONLY a valid JSON array with exactly 5 objects. No markdown, no code fences, no explanation.
Each object must have exactly these fields:
- "direction_id": "Direction 1" through "Direction 5"
- "title": A short, descriptive title for the research direction
- "gap": 1-2 sentences describing the specific limitation or open problem in the corpus that motivates this direction. MUST cite at least one [P#].
- "approach": 2-3 sentences describing the concrete method or system you would build. Be specific — name techniques, architectures, or algorithms, not just categories.
- "evaluation": 1-2 sentences describing how you would measure success. Name a specific benchmark, metric, dataset, or experimental design.

QUALITY RULES:
1. Each direction must be 60-90 words total (across gap + approach + evaluation). You may go up to 100 words if needed for the evaluation method.
2. The "gap" field MUST cite at least one [P#] paper that reveals the limitation.
3. The "approach" field must name SPECIFIC techniques (e.g., "fine-tune a reward model using DPO on tool-use traces" NOT "improve the model").
4. The "evaluation" field must name a SPECIFIC benchmark or metric (e.g., "measure pass@1 on HumanEval" NOT "evaluate performance").
5. Do NOT be vague. "Future work should explore this" is PENALIZED.
6. Do NOT repeat what a corpus paper already does — EXTEND beyond it.
7. Each direction should draw on different papers to ensure diversity.

PAPER SUMMARIES:

{paper_summaries_text}

DETAILED EXCERPTS FROM PAPERS:

{embedding_context}

Output ONLY the JSON array with exactly 5 research directions:"""

    # 6. Call Gemini
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=gemini_prompt,
        )
        raw_response = response.text.strip()

        # Clean up markdown fences
        if raw_response.startswith("```"):
            raw_response = raw_response.split("\n", 1)[1] if "\n" in raw_response else raw_response[3:]
        if raw_response.endswith("```"):
            raw_response = raw_response[:-3].strip()

        directions = json.loads(raw_response)

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini returned invalid JSON. Raw response: {raw_response[:500]}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini API call failed: {str(e)}",
        )

    result = {
        "future_directions": directions,
        "total_directions": len(directions),
        "paper_references": paper_reference,
    }

    # 7. Write to future_directions.json (overwrite each time)
    with open("future_directions.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


SURVEYS_DIR = "Surveys"


@app.get("/Reflection")
async def reflection():
    """
    Compares the generated mini-survey (literature_summary.json, key_claims.json,
    future_directions.json) against a published comparison survey (S1.pdf from
    Surveys/) and produces a 400-600 word critical reflection with exactly four
    required subheadings.
    """
    # 1. Validate prerequisites
    survey_path = os.path.join(SURVEYS_DIR, "S1.pdf")
    if not os.path.exists(survey_path):
        raise HTTPException(
            status_code=400,
            detail=f"Comparison survey not found at '{survey_path}'.",
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY not found in environment.",
        )

    # Check that generated files exist
    for fname in ["literature_summary.json", "key_claims.json", "future_directions.json"]:
        if not os.path.exists(fname):
            raise HTTPException(
                status_code=400,
                detail=f"'{fname}' not found. Please run the corresponding endpoint first.",
            )

    # 2. Parse the comparison survey PDF
    try:
        loader = PyPDFDirectoryLoader(SURVEYS_DIR)
        survey_docs = loader.load()
        # Filter to S1.pdf only
        survey_pages = [
            d.page_content for d in survey_docs
            if os.path.basename(d.metadata.get("source", "")) == "S1.pdf"
        ]
        survey_text = "\n\n".join(survey_pages)
        # Cap at ~15000 chars to stay within context limits
        if len(survey_text) > 15000:
            survey_text = survey_text[:15000] + "\n\n...[Survey text truncated for length]..."
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to parse survey PDF: {str(e)}",
        )

    # 3. Load our generated content
    try:
        with open("literature_summary.json", "r") as f:
            lit_summary_data = json.load(f)
        with open("key_claims.json", "r") as f:
            key_claims_data = json.load(f)
        with open("future_directions.json", "r") as f:
            future_data = json.load(f)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load generated JSON files: {str(e)}",
        )

    our_literature_summary = lit_summary_data.get("literature_summary", "")
    our_paper_refs = lit_summary_data.get("paper_references", {})

    our_claims = json.dumps(key_claims_data.get("claims", []), indent=2)
    our_future = json.dumps(future_data.get("future_directions", []), indent=2)

    # Build a readable paper reference list
    ref_lines = [f"  {k}: {v}" for k, v in our_paper_refs.items()]
    ref_block = "\n".join(ref_lines)

    # 4. Build the Gemini prompt
    gemini_prompt = f"""You are an expert academic reviewer. You will compare a student's mini-survey against a published comparison survey [S1].

The student's mini-survey was generated from a corpus of research papers with these labels:
{ref_block}

STUDENT'S MINI-SURVEY CONTENT:

--- Literature Summary ---
{our_literature_summary}

--- Key Claims (JSON) ---
{our_claims}

--- Future Research Directions (JSON) ---
{our_future}

---

COMPARISON SURVEY [S1] TEXT:
{survey_text}

---

YOUR TASK: Write a 400-600 word critical reflection comparing the student's mini-survey to the comparison survey [S1]. You may cite the comparison survey as [S1].

You MUST include ALL FOUR of the following subheadings, in this exact order:

1. **What the survey covers that we did not**
   Be specific. What topic, method, or theme does [S1] address that our mini-survey omits? Why does the omission make sense given the corpus constraint? (Our corpus was limited to 10 papers labeled P1-P10.)

2. **What we cover that the survey underplays**
   Where does our corpus-focused analysis reveal something the broader survey [S1] glosses over or misses entirely? Cite specific [P#] papers.

3. **One evaluation weakness common to both**
   Identify a shared limitation in how both our mini-survey and [S1] evaluate or validate claims about LLM agents.

4. **One concrete improvement you would make next**
   If you had more time, what is the single highest-value change you would make to improve the quality of the mini-survey?

RULES:
- Stay between 400-600 words. You may go up to 650 if the comparison genuinely benefits.
- Do NOT exceed 650 words.
- Use [S1] to cite the comparison survey and [P#] to cite corpus papers.
- Be specific and critical, not generic.
- Every subheading paragraph must have substance and specific references.
- Do NOT include a word count or meta-commentary in your output.
- Output ONLY the reflection text with the four subheadings."""

    # 5. Call Gemini
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=gemini_prompt,
        )
        reflection_text = response.text.strip()

        # Clean up any word count meta-line
        import re
        reflection_text = re.sub(
            r'\n*\s*[Ww]ord [Cc]ount:?.*$', '', reflection_text
        ).strip()

        # If over 650 words, ask Gemini to condense properly
        word_count_check = len(reflection_text.split())
        if word_count_check > 650:
            condense_prompt = (
                f"The following reflection is {word_count_check} words long. "
                "It must be between 600 and 650 words. Condense it to exactly 600-650 words "
                "while preserving ALL four subheadings, all [S1] and [P#] citations, and the "
                "substance of each paragraph. Do NOT add meta-commentary or word counts. "
                "Output ONLY the condensed reflection.\n\n"
                f"{reflection_text}"
            )
            condense_response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=condense_prompt,
            )
            reflection_text = condense_response.text.strip()
            reflection_text = re.sub(
                r'\n*\s*[Ww]ord [Cc]ount:?.*$', '', reflection_text
            ).strip()

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini API call failed: {str(e)}",
        )

    word_count = len(reflection_text.split())

    result = {
        "reflection": reflection_text,
        "word_count": word_count,
        "comparison_survey": "S1.pdf",
        "paper_references": our_paper_refs,
    }

    # 6. Write to reflection.json (overwrite each time)
    with open("reflection.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


@app.get("/References")
async def references():
    """
    Extracts formatted bibliographic references from all corpus papers (P1-P10)
    and the comparison survey (S1). Uses the first pages of each PDF to identify
    author, title, arXiv ID or venue, and year.
    """
    import re

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY not found in environment.",
        )

    # 1. Load first 2 pages of each corpus paper
    if not os.path.exists(PAPERS_DIR):
        raise HTTPException(status_code=400, detail=f"'{PAPERS_DIR}' directory not found.")

    try:
        loader = PyPDFDirectoryLoader(PAPERS_DIR)
        all_docs = loader.load()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load papers: {str(e)}")

    # Group pages by source file, keep only first 2 pages per paper
    paper_first_pages = {}
    for d in all_docs:
        source = os.path.basename(d.metadata.get("source", ""))
        page = d.metadata.get("page", 0)
        if source and page < 2:
            if source not in paper_first_pages:
                paper_first_pages[source] = ""
            paper_first_pages[source] += d.page_content + "\n"

    # Derive P# labels from filenames
    paper_entries = []
    for source in sorted(paper_first_pages.keys()):
        match = re.match(r'^[Pp](\d+)', source)
        if match:
            label = f"P{match.group(1)}"
        else:
            label = source
        paper_entries.append({
            "label": label,
            "source": source,
            "first_pages": paper_first_pages[source][:3000],  # Cap per paper
        })

    # 2. Also load first 2 pages of S1.pdf from Surveys/
    survey_entry = None
    survey_path = os.path.join(SURVEYS_DIR, "S1.pdf")
    if os.path.exists(survey_path):
        try:
            survey_loader = PyPDFDirectoryLoader(SURVEYS_DIR)
            survey_docs = survey_loader.load()
            survey_text = ""
            for d in survey_docs:
                src = os.path.basename(d.metadata.get("source", ""))
                page = d.metadata.get("page", 0)
                if src == "S1.pdf" and page < 2:
                    survey_text += d.page_content + "\n"
            if survey_text:
                survey_entry = {
                    "label": "S1",
                    "source": "S1.pdf",
                    "first_pages": survey_text[:3000],
                }
        except Exception:
            pass  # Survey is optional

    # 3. Build the prompt
    paper_blocks = []
    for entry in sorted(paper_entries, key=lambda x: int(re.search(r'\d+', x['label']).group())):
        paper_blocks.append(f"[{entry['label']}] Filename: {entry['source']}\n{entry['first_pages']}")

    if survey_entry:
        paper_blocks.append(f"[{survey_entry['label']}] Filename: {survey_entry['source']}\n{survey_entry['first_pages']}")

    all_papers_text = "\n\n===\n\n".join(paper_blocks)

    total_refs = len(paper_entries) + (1 if survey_entry else 0)

    gemini_prompt = f"""You are an expert bibliographer. Below are the first pages of {total_refs} research papers. Extract the bibliographic reference for EACH paper.

OUTPUT FORMAT (CRITICAL):
Output ONLY a valid JSON array. No markdown, no code fences, no explanation.
Each object must have exactly these fields:
- "id": The paper label (e.g., "P1", "P2", ..., "S1")
- "reference": A single formatted reference string in this format:
  Author(s), "Title," arXiv:XXXX.XXXXX / Venue Name, Year.

RULES:
1. Extract the ACTUAL author names, title, year, and arXiv ID or venue from each paper's first page.
2. Use the standard citation format: Author(s), "Title," arXiv:ID or Venue, Year.
3. If you cannot determine a field, make your best guess from the available text.
4. List authors as: LastName, FirstInitial. For multiple authors use "and" before the last, or "et al." if more than 3.
5. Output exactly {total_refs} references — one per paper.
6. Order by paper label: P1, P2, ..., P10, S1.

PAPER FIRST PAGES:

{all_papers_text}

Output ONLY the JSON array:"""

    # 4. Call Gemini
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=gemini_prompt,
        )
        raw_response = response.text.strip()

        # Clean up markdown fences
        if raw_response.startswith("```"):
            raw_response = raw_response.split("\n", 1)[1] if "\n" in raw_response else raw_response[3:]
        if raw_response.endswith("```"):
            raw_response = raw_response[:-3].strip()

        refs = json.loads(raw_response)

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini returned invalid JSON. Raw response: {raw_response[:500]}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gemini API call failed: {str(e)}",
        )

    result = {
        "references": refs,
        "total_references": len(refs),
    }

    # 5. Write to references.json (overwrite each time)
    with open("references.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result
