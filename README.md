<div align="center">

# 🎮 Godot Docs RAG Assistant

**A fully local, multi-agent Retrieval-Augmented Generation system that answers Godot Engine questions directly from the official documentation — no API keys, no cloud, no paid services.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Agents-LangGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![ChromaDB](https://img.shields.io/badge/Vector%20store-ChromaDB-FF6B6B)](https://www.trychroma.com/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20qwen2.5--coder%3A3b-black)](https://ollama.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[Overview](#-overview) · [Architecture](#-architecture) · [Demo](#-demo) · [Benchmark](#-retrieval-benchmark) · [Quickstart](#-quickstart) · [Design decisions](#-design-decisions)

</div>

<p align="center">
  <img src="docs/screenshots/demo-answer.png" alt="RAG assistant answering a Godot question in the terminal" width="720">
</p>

---

## 📖 Overview

Large language models confidently invent APIs that don't exist. This project fixes that for Godot by grounding every answer in the engine's official documentation: **1,582 reStructuredText files → 32,983 embedded chunks → a multi-agent graph** that classifies the question, retrieves evidence, critiques its own retrieval, and only then writes an answer with programmatic source citations.

Everything runs on a laptop CPU through [Ollama](https://ollama.com) and a local ChromaDB store — questions and documents never leave the machine.

### Highlights

- **Three cooperating agents** orchestrated as a LangGraph `StateGraph` with conditional routing, query decomposition, and a self-critique retry loop.
- **Rejects out-of-scope questions** before touching the vector store (saves compute, prevents off-topic hallucinations).
- **Decomposes complex questions** ("compare 2D and 3D physics") into independent sub-queries, each retrieved and validated separately.
- **Searches, then evaluates its own search** — if evidence is weak, a reformulator rewrites the query and retries up to 3 times, falling back to best-effort chunks instead of failing.
- **100 % accurate citations**: the `## Sources` footer is generated from validated chunk metadata in Python, not by the LLM.
- **Empirically tuned chunking**: a 34-configuration grid search showed that 128-token chunks / 32-token overlap beat the naive 500/50 setting — and explained why (the embedding model's 256-token context window silently truncates longer chunks).
- **Interactive embedding-space explorer**: UMAP projection of all 32,983 chunk vectors with hover metadata.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    U([User question]) --> QA["1 · Query Analyzer<br/>qwen2.5-coder:3b"]
    QA -->|out_of_scope| OOS[Out-of-scope response]
    OOS --> E([Answer with Sources])
    QA -->|"specific / complex<br/>(+ sub-queries)"| R["2a · Retriever<br/>ChromaDB · top-5 cosine"]
    R --> EV{"2b · Evaluator<br/>evidence sufficient?"}
    EV -->|"no · attempt &lt; 3"| RF[Reformulate query]
    RF --> R
    EV -->|"no · attempt = 3"| BE[Keep best-effort chunks]
    BE --> C
    EV -->|yes| C{"More sub-queries?"}
    C -->|yes| R
    C -->|no| S["3 · Synthesizer<br/>qwen2.5-coder:3b"]
    S --> E
```

The graph is compiled from [`src/inference.py`](src/inference.py); the diagram above is also exported by [`src/generate_graph.py`](src/generate_graph.py) (ASCII, Mermaid, and PNG).

### What each agent does

| # | Agent | Responsibility | Key detail |
|---|-------|----------------|------------|
| 1 | **Query Analyzer** | Classifies the question as `specific`, `complex`, or `out_of_scope`; splits complex questions into sub-queries. Returns strict JSON. | Out-of-scope questions short-circuit to a friendly refusal — no retrieval, no LLM synthesis. |
| 2 | **Retriever + Evaluator** | Retrieves the top-5 chunks, then asks the LLM whether they contain *any* usable evidence. Loops through reformulation up to `MAX_RETRIES = 3`. | The evaluator prompt is deliberately *generous*: a small 3B model rejects everything if asked for perfect evidence, so the loop never terminates otherwise. |
| 3 | **Synthesizer** | Writes a markdown answer using **only** the validated chunks, then Python appends a `## Sources` section from chunk metadata. | Citations are deterministic — the LLM is never trusted to produce them. |

**Why the loop matters:** single-shot RAG fails silently when the top-5 are off-topic. Here the evaluator forces a second (and third) look with different vocabulary, while the best-effort fallback keeps latency bounded.

---

## 🎬 Demo

### Retry loop in action

When the first retrieval is judged insufficient, the query is rewritten and searched again:

<p align="center">
  <img src="docs/screenshots/demo-retry.png" alt="Reformulation and retry loop" width="720">
</p>

### Out-of-scope guardrail

Questions unrelated to Godot are rejected before any vector search:

<p align="center">
  <img src="docs/screenshots/demo-out-of-scope.png" alt="Out-of-scope question rejected" width="720">
</p>

### Embedding space (UMAP)

32,983 chunks projected to 2D with UMAP, coloured by heading depth:

<p align="center">
  <img src="docs/screenshots/embeddings-umap.png" alt="UMAP projection of the embedding space" width="820">
</p>

▶️ A 48-second recording of the terminal assistant is available at [`docs/live_demo.mp4`](docs/live_demo.mp4).

---

## 📊 Retrieval benchmark

Chunk size is the single most consequential RAG hyperparameter, so it was chosen empirically instead of guessed.

**Protocol** — 34 `(chunk_size, overlap)` configurations were swept over the first 200 `.rst` files. Each configuration was evaluated on **69 queries** (59 auto-generated from section titles + 10 hand-written). A query is a *hit@k* if the expected source file appears in the top-k retrieved chunks; MRR measures the rank of that file.

| Chunk size | Overlap | Chunks | hit@1 | hit@3 | **hit@5** | **MRR** |
|-----------:|--------:|-------:|------:|------:|----------:|--------:|
| **128** | **32** | 4,097 | 0.565 | 0.667 | **0.681** | **0.612** |
| 128 | 0 | 3,476 | 0.551 | 0.638 | 0.667 | 0.597 |
| 192 | 128 | 4,904 | 0.551 | 0.623 | 0.652 | 0.594 |
| 192 | 64 | 3,225 | 0.536 | 0.623 | 0.652 | 0.586 |
| 448 | 32 | 1,834 | 0.551 | 0.623 | 0.652 | 0.594 |
| 512 | 32 | 1,755 | 0.536 | 0.609 | 0.652 | 0.582 |

Full sweep → [`results/chunk_sweep_results.csv`](results/chunk_sweep_results.csv) · heatmap → [`results/chunk_sweep.png`](results/chunk_sweep.png)

**The interesting part:** the original pipeline used 500-token chunks with 50-token overlap. But `all-MiniLM-L6-v2` has a hard **256-token** input limit, so every longer chunk was being silently truncated — half the text never reached the embedding. The sweep confirmed it: quality peaks at 128 tokens and degrades above 256. Reproduce with `python src/optimize_chunks.py`.

---

## 🚀 Quickstart

### Prerequisites

| Requirement | Version | Check |
|-------------|---------|-------|
| Python | 3.11 / 3.12 | `python3 --version` |
| [Ollama](https://ollama.com/download) | recent | `ollama --version` |
| `qwen2.5-coder:3b` | — | `ollama list` |

```bash
ollama pull qwen2.5-coder:3b
```

### Setup

```bash
git clone https://github.com/<your-username>/godot-docs-rag.git
cd godot-docs-rag

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> All commands below are run **from the repository root** — the scripts use relative paths (`./godot-docs`, `./embeddings`).

### 1 · Build the knowledge base

Clones `godotengine/godot-docs`, parses every `.rst` file, chunks each section, embeds the chunks, and persists them to ChromaDB. Roughly 5–10 minutes on first run; later runs pull only the delta.

```bash
python src/ingest_godot_docs.py
```

Creates `./godot-docs/` (source, ~440 MB) and `./embeddings/` (ChromaDB store, ~230 MB). Both are git-ignored.

### 2 · Chat

```bash
python src/inference.py
```

| Command | Effect |
|---------|--------|
| `/single`, `/s` | Single-shot mode — every query is independent (default) |
| `/history`, `/h` | Conversation mode — the last exchanges are added as context |
| `/clear`, `/c` | Clear conversation history |
| `/help`, `/?` | Show commands |
| `/quit`, `/q` | Exit (`Ctrl+D` also works) |
| `Ctrl+C` | Interrupt the current generation |

Try:

```text
How do I create a 2D sprite?
Compare 2D and 3D physics engines
Write a GDScript character controller
What does `@onready` do?
```

### 3 · Optional extras

```bash
python src/visualize_embeddings.py   # UMAP explorer → embeddings_viz.html + .png
python src/optimize_chunks.py        # chunk-size sweep → chunk_sweep_results.csv
python src/generate_graph.py         # agent graph → ASCII / Mermaid / PNG
```

---

## 📁 Project structure

```text
godot-docs-rag/
├── src/
│   ├── ingest_godot_docs.py     # clone → parse RST → chunk → embed → ChromaDB
│   ├── inference.py             # 3-agent LangGraph RAG + Rich terminal UI
│   ├── optimize_chunks.py       # 34-config chunk-size/overlap grid search
│   ├── visualize_embeddings.py  # UMAP 2D projection of the chunk space
│   └── generate_graph.py        # export the agent graph (ASCII / Mermaid / PNG)
├── results/
│   ├── chunk_sweep_results.csv  # all 34 configurations, with metrics
│   └── chunk_sweep.png          # hit@5 heatmap
├── docs/
│   ├── screenshots/             # terminal demo + UMAP screenshots
│   ├── live_demo.mp4            # 48-second terminal recording
│   ├── architecture.png         # exported LangGraph diagram
│   └── report.pdf               # full university report (Greek, 8 pages)
├── requirements.txt
├── pyproject.toml               # ruff + pyright config, project metadata
├── LICENSE
└── README.md
```

Generated at runtime and git-ignored: `godot-docs/`, `embeddings/`, `embeddings_sweep/`, `embeddings_viz.*`, `chunk_sweep*`, `graph_*`.

---

## 🧠 Design decisions

**1. Chunk size was measured, not guessed.**
The pipeline started at 500 tokens / 50 overlap. Benchmarks exposed the embedding model's 256-token truncation, and the sweep picked 128/32 as the best hit@5 and MRR config. This is the project's clearest example of using evaluation to drive a design choice.

**2. The evaluator prompt had to become *lenient*.**
A strict "are these chunks sufficient?" prompt made the 3B model reject almost every retrieval, causing endless retries. Reframing the question as "do these chunks contain *any* useful, even tangential, information?" made the loop converge while still catching genuinely off-topic retrievals.

**3. Citations are generated by code, not by the LLM.**
Inline `[DOC: file.rst]` tags were ignored by the small model no matter how the prompt was worded. The synthesizer now only writes prose; Python collects the validated chunks' `source_file`/`title` metadata and appends the `## Sources` footer — 100 % attribution accuracy by construction.

**4. A missing state field caused silent data loss.**
When the retry budget was exhausted, the fallback path dropped the chunks it had already retrieved because `current_chunks` wasn't declared in the LangGraph `TypedDict`. Declaring it explicitly and extending `validated_chunks` in the fallback made the best-effort path reliable.

**5. 3B parameters, deliberately.**
`qwen2.5-coder:3b` at `temperature=0.1` follows JSON-formatting instructions well enough to drive the routing graph, runs comfortably on CPU, and keeps the whole stack free. Prompts are short and schema-constrained rather than clever.

---

## 🧰 Tech stack

| Layer | Technology |
|-------|-----------|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalised) |
| Vector store | ChromaDB (persistent, local, cosine) |
| LLM | `qwen2.5-coder:3b` via Ollama, `temperature=0.1` |
| Orchestration | LangGraph `StateGraph` (conditional edges, cycles, typed state) |
| Chunking | `tiktoken` (`cl100k_base`) |
| Dimensionality reduction | UMAP |
| Terminal UI | `rich` (panels, markdown, spinners, Monokai themes) |
| Plots | Plotly (+ Kaleido for static exports) |

**Privacy:** no outbound traffic except the one-time `git clone` of `godotengine/godot-docs` and the one-time Hugging Face model download. No API keys are used anywhere.

---

## ⚠️ Limitations & next steps

- **Retrieval is dense-only.** A hybrid BM25 + vector retriever, or a cross-encoder re-ranker, would likely lift hit@5 further — the current 0.681 leaves room.
- **The 3B model has a short effective context.** Answers over many chunks can lose detail; a larger local model (7B–14B) or map-reduce synthesis would help.
- **The benchmark is self-retrieval** (section titles → their own file). It measures retrieval sanity, not end-to-end answer correctness — a small human-graded QA set is the natural next step.
- **The docs snapshot is whatever was cloned last.** Re-running ingestion keeps it current, but results in this README correspond to one snapshot.
- **No automated tests yet.** The sweep script is the de-facto regression harness for retrieval.

---

## 📄 Report & license

- **Full write-up** (Greek): [`docs/report.pdf`](docs/report.pdf) — architecture, prompts, design trade-offs, and evaluation screenshots.
- **Code:** [MIT](LICENSE).
- **Godot documentation** is © the Godot Engine contributors, licensed [CC BY 4.0](https://github.com/godotengine/godot-docs/blob/master/LICENSE.txt). It is cloned at runtime and not redistributed here.

<sub>Developed as a university course project at the Department of Mathematics, University of Patras (course by Prof. Michael N. Vrahatis).</sub>
