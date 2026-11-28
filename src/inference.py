#!/usr/bin/env python3
"""
RAG Chat — Godot Engine Documentation Assistant
=================================================
Terminal chat interface with two modes (single / history), backed by
3 LangGraph agents running locally via Ollama (qwen2.5-coder:3b).

Agents:
  1. Query Analyzer   – classify, decompose, or reject the query
  2. Retriever + Evaluator – vector search with self-critique loop (max 3 retries)
  3. Synthesizer       – produce a cited, natural-language answer with Sources footer

Shortcuts during chat:
  /single    – switch to single-shot mode (every query isolated)
  /history   – switch to conversation history mode
  /clear     – clear conversation history
  /quit, /q  – exit

Under the hood:
  Embeddings:   all-MiniLM-L6-v2 (384-dim, L2-normalized)
  Chunk config: 128 tokens / 32 overlap (chosen via grid-search sweep,
                hit@5=0.681, MRR=0.612 on 69 test queries — see optimize_chunks.py)
  Vector store: ChromaDB (persistent, 32,983 chunks across 1,582 .rst files)
  LLM:          qwen2.5-coder:3b via Ollama (temperature=0.1)
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from rich import box
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.text import Text

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(level=logging.WARNING)  # quiet down langchain noise
log = logging.getLogger("inference")
log.setLevel(logging.INFO)

# ── Config ────────────────────────────────────────────────────────────
EMBEDDINGS_DIR  = Path("./embeddings")
CHROMA_COLLECTION = "godot_docs"
OLLAMA_MODEL    = "qwen2.5-coder:3b"
OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_RETRIES     = 3
TOP_K           = 5

# ── ChromaDB vector store ────────────────────────────────────────────
embedding_fn = HuggingFaceEmbeddings(model_name=f"sentence-transformers/{EMBEDDING_MODEL}")
vectorstore = Chroma(
    collection_name=CHROMA_COLLECTION,
    embedding_function=embedding_fn,
    persist_directory=str(EMBEDDINGS_DIR.resolve()),
)

# ── LLM ───────────────────────────────────────────────────────────────
llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.1)

# ══════════════════════════════════════════════════════════════════════
#   LANGGRAPH STATE & AGENTS
# ══════════════════════════════════════════════════════════════════════

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    original_query: str
    sub_queries: list[str]
    current_sub_idx: int
    retrieval_attempts: int
    current_chunks: list[dict]
    validated_chunks: list[dict]
    final_answer: str
    status: str          # "specific" | "complex" | "out_of_scope"

# ── 1. QUERY ANALYZER ─────────────────────────────────────────────────
QUERY_ANALYZER_PROMPT = """You are a query analyzer for a Godot Engine documentation RAG system.

Analyze the user's question and output a JSON object with exactly these fields:
{
  "type": "specific" | "complex" | "out_of_scope",
  "reasoning": "brief explanation",
  "sub_queries": ["sub1","sub2"]   // only for type=complex, otherwise empty list
}

Rules:
- "specific": a single, clear question about Godot Engine that can be answered directly
- "complex": involves comparison, multi-step reasoning, or multiple independent topics → break into separate sub-queries
- "out_of_scope": not about Godot Engine at all (e.g., general programming unrelated to Godot, history, politics, cooking)

Output ONLY the JSON object, nothing else."""


def query_analyzer(state: AgentState) -> AgentState:
    query = state["original_query"]
    log.info("  [Query Analyzer] Analyzing: %s", query[:100])

    response = llm.invoke([HumanMessage(content=QUERY_ANALYZER_PROMPT + "\n\nUser query: " + query)])

    # Parse JSON from response
    content = response.content.strip()
    # Remove markdown fences if present
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        log.warning("  [Query Analyzer] JSON parse failed, falling back to 'specific'")
        result = {"type": "specific", "reasoning": "fallback", "sub_queries": []}

    qtype = result.get("type", "specific")
    state["status"] = qtype
    state["sub_queries"] = result.get("sub_queries", []) if qtype == "complex" else [query]
    state["current_sub_idx"] = 0
    state["retrieval_attempts"] = 0
    state["validated_chunks"] = []

    log.info("  [Query Analyzer] Type: %s, Sub-queries: %s", qtype, state["sub_queries"])
    return state


def route_after_analyzer(state: AgentState) -> Literal["out_of_scope_handler", "retriever"]:
    if state["status"] == "out_of_scope":
        return "out_of_scope_handler"
    return "retriever"


def out_of_scope_handler(state: AgentState) -> AgentState:
    state["final_answer"] = (
        "⚠️  This question appears to be **out of scope** for the Godot Engine documentation.\n\n"
        "I can help with topics like:\n"
        "- Godot's scripting API (GDScript, C#)\n"
        "- Scene and node architecture\n"
        "- 2D/3D rendering and physics\n"
        "- Editor usage and project setup\n"
        "- Shaders, materials, and animation\n\n"
        "Please ask a Godot-related question!"
    )
    state["status"] = "out_of_scope"
    return state


# ── 2. RETRIEVER + EVALUATOR ──────────────────────────────────────────
EVALUATOR_PROMPT = """You are a relevance evaluator for a Godot Engine RAG system.

User question: {query}

Retrieved document chunks:
{chunks}

Evaluate whether these chunks contain ANY useful Godot-related information that helps answer the query — even partially.

Be GENEROUS: mark sufficient=true if the chunks are even tangentially relevant (e.g., mention Godot features, nodes, APIs, or workflows related to the question). Only mark sufficient=false if ALL chunks are completely unrelated to Godot or entirely off-topic.

Output a JSON object:
{{
  "sufficient": true | false,
  "reasoning": "brief explanation"
}}

Output ONLY the JSON object, nothing else."""

REFORMULATE_PROMPT = """The previous search for "{query}" did not return sufficient results.

Reformulate the query to be more specific or use different keywords that might match Godot documentation better.
Focus on Godot-specific terminology (GDScript, nodes, scenes, signals, shaders, etc.).

Output ONLY the reformulated query string, nothing else."""


def retriever(state: AgentState) -> AgentState:
    queries = state["sub_queries"]
    idx = state["current_sub_idx"]
    if idx >= len(queries):
        # All sub-queries processed
        return state

    query = queries[idx]
    attempt = state["retrieval_attempts"]

    log.info("  [Retriever] Searching for: %s (attempt %d/%d)", query[:80], attempt + 1, MAX_RETRIES)

    docs = vectorstore.similarity_search_with_score(query, k=TOP_K)

    chunks = []
    for doc, score in docs:
        # Convert cosine distance to similarity (Chroma uses distance)
        sim = 1.0 - score if score <= 1.0 else 1.0 / (1.0 + score)
        chunks.append({
            "content": doc.page_content,
            "source_file": doc.metadata.get("source_file", "?"),
            "title": doc.metadata.get("title", "?"),
            "section_path": doc.metadata.get("section_path", "?"),
            "relevance": round(sim, 4),
        })

    state["current_chunks"] = chunks
    return state


def evaluator(state: AgentState) -> AgentState:
    chunks = state.get("current_chunks", [])
    idx = state["current_sub_idx"]
    query = state["sub_queries"][idx]

    if not chunks:
        state["retrieval_attempts"] += 1
        return state

    # Format chunks for the evaluator
    formatted = []
    for i, c in enumerate(chunks, 1):
        formatted.append(f"[Chunk {i}] Source: {c['source_file']} | Title: {c['title']}\n{c['content'][:500]}...")
    chunks_text = "\n\n".join(formatted)

    log.info("  [Evaluator] Checking %d chunks for relevance...", len(chunks))

    response = llm.invoke([
        HumanMessage(content=EVALUATOR_PROMPT.format(query=query, chunks=chunks_text))
    ])

    content = response.content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        log.warning("  [Evaluator] JSON parse failed, assuming insufficient")
        result = {"sufficient": False, "reasoning": "parse error"}

    if result.get("sufficient", False):
        # Add validated chunks
        state["validated_chunks"].extend(chunks)
        state["current_sub_idx"] += 1
        state["retrieval_attempts"] = 0
        log.info("  [Evaluator] ✓ Chunks sufficient, moving to next sub-query")
    else:
        state["retrieval_attempts"] += 1
        log.info("  [Evaluator] ✗ Insufficient: %s", result.get("reasoning", "?")[:80])

    return state


def reformulate(state: AgentState) -> AgentState:
    idx = state["current_sub_idx"]
    original = state["sub_queries"][idx]

    log.info("  [Reformulate] Reformulating: %s", original[:80])

    response = llm.invoke([
        HumanMessage(content=REFORMULATE_PROMPT.format(query=original))
    ])
    new_query = response.content.strip().strip('"').strip("'")
    state["sub_queries"][idx] = new_query
    return state


def route_after_eval(state: AgentState) -> Literal["retriever", "reformulate", "collect_done"]:
    idx = state["current_sub_idx"]
    if idx >= len(state["sub_queries"]):
        return "collect_done"

    attempts = state["retrieval_attempts"]
    if attempts > 0 and attempts >= MAX_RETRIES:
        # Save whatever chunks we got anyway — best-effort
        log.info("  → Max retries reached — using best-effort chunks")
        chunks = state.get("current_chunks", [])
        if chunks:
            state["validated_chunks"].extend(chunks)
        state["current_sub_idx"] += 1
        state["retrieval_attempts"] = 0
        if state["current_sub_idx"] >= len(state["sub_queries"]):
            return "collect_done"
        return "retriever"

    if attempts > 0:
        return "reformulate"
    return "retriever"


def collect_done(state: AgentState) -> Literal["retriever", "synthesizer"]:
    if state["current_sub_idx"] < len(state["sub_queries"]):
        return "retriever"
    return "synthesizer"


# ── 3. SYNTHESIZER ────────────────────────────────────────────────────
SYNTHESIZER_PROMPT = """You answer questions about the Godot Engine using ONLY the document chunks below.

Rules:
1. ONLY use the provided chunks — no outside knowledge
2. If information is missing, say "The documentation does not cover…"
3. Use markdown: headings, lists, code blocks
4. Be clear, concise, and well-structured

User question: {query}

Document chunks:
{chunks}

Now produce your answer:"""


NO_INFO_MSG = (
    "I couldn't find sufficient information in the Godot documentation to fully answer your question.\n\n"
    "This might mean:\n"
    "- The relevant pages weren't retrieved effectively — try rephrasing\n"
    "- This topic isn't covered in the Godot docs I have indexed\n"
    "- The question requires external knowledge beyond Godot\n\n"
    "Here's what I found that may be tangentially related:\n\n{partial}"
)


def synthesizer(state: AgentState) -> AgentState:
    query = state["original_query"]
    chunks = state.get("validated_chunks", [])

    if not chunks:
        state["final_answer"] = NO_INFO_MSG.format(partial="_(no chunks retrieved at all)_")
        return state

    log.info("  [Synthesizer] Synthesizing answer from %d chunks...", len(chunks))

    # Deduplicate by content
    seen = set()
    unique = []
    for c in chunks:
        key = c["content"][:80]
        if key not in seen:
            seen.add(key)
            unique.append(c)

    formatted = []
    for i, c in enumerate(unique, 1):
        formatted.append(
            f"[Chunk {i}]\n"
            f"Source: {c['source_file']}\n"
            f"Title: {c['title']}\n"
            f"Content: {c['content']}"
        )
    chunks_text = "\n\n---\n\n".join(formatted)

    response = llm.invoke([
        HumanMessage(content=SYNTHESIZER_PROMPT.format(query=query, chunks=chunks_text))
    ])

    answer = response.content.strip()

    # ── Append a "Sources" section ──
    # Collect unique source files with their titles
    seen_sources: dict[str, str] = {}
    for c in unique:
        sf = c["source_file"]
        if sf not in seen_sources:
            seen_sources[sf] = c["title"]

    if seen_sources:
        sources_block = "\n\n---\n## Sources\n"
        for sf, title in seen_sources.items():
            title_str = f" — {title}" if title else ""
            sources_block += f"- `{sf}`{title_str}\n"
        answer += sources_block

    state["final_answer"] = answer
    log.info("  [Synthesizer] Answer length: %d chars, %d sources", len(answer), len(seen_sources))
    return state


# ── Building the LangGraph ────────────────────────────────────────────
def build_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("query_analyzer", query_analyzer)
    builder.add_node("out_of_scope_handler", out_of_scope_handler)
    builder.add_node("retriever", retriever)
    builder.add_node("evaluator", evaluator)
    builder.add_node("reformulate", reformulate)
    builder.add_node("synthesizer", synthesizer)

    builder.set_entry_point("query_analyzer")

    builder.add_conditional_edges("query_analyzer", route_after_analyzer, {
        "out_of_scope_handler": "out_of_scope_handler",
        "retriever": "retriever",
    })

    builder.add_edge("out_of_scope_handler", END)

    builder.add_edge("retriever", "evaluator")

    builder.add_conditional_edges("evaluator", route_after_eval, {
        "retriever": "retriever",
        "reformulate": "reformulate",
        "collect_done": "synthesizer",
    })

    builder.add_edge("reformulate", "retriever")
    builder.add_edge("synthesizer", END)

    return builder.compile()

graph = build_graph()

# ══════════════════════════════════════════════════════════════════════
#   CHAT UI  (styled with Rich)
# ══════════════════════════════════════════════════════════════════════

console = Console()


def _banner() -> None:
    console.print()
    console.print(
        Panel(
            "🎮  [bold white]Godot Engine RAG Assistant[/]  🎮\n"
            "[dim]qwen2.5-coder:3b  │  ChromaDB  │  LangGraph[/]",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )


def _help_text() -> None:
    console.print()
    console.print("  [bold]/single[/], [bold]/s[/]    Switch to [bold cyan]SINGLE[/] mode (isolated queries)")
    console.print("  [bold]/history[/], [bold]/h[/]   Switch to [bold yellow]HISTORY[/] mode (conversation memory)")
    console.print("  [bold]/clear[/], [bold]/c[/]    Clear conversation history")
    console.print("  [bold]/help[/], [bold]/?[/]     Show this message")
    console.print("  [bold]/quit[/], [bold]/q[/]     Exit")
    console.print("  [bold]Ctrl+C[/]         Interrupt generation")
    console.print("  [bold]Ctrl+D[/]         Exit")
    console.print()


def run_chat() -> None:
    _banner()
    _help_text()

    mode: Literal["single", "history"] = "single"
    chat_history: list[BaseMessage] = []

    while True:
        # ── Prompt with colour ──
        if mode == "single":
            prompt = Text.assemble(
                "\n", ("[", "dim"), ("SINGLE", "bold cyan"), ("]", "dim"),
                (" You: ", "bold green"),
            )
        else:
            prompt = Text.assemble(
                "\n", ("[", "dim"), ("HISTORY", "bold yellow"), ("]", "dim"),
                (" You: ", "bold green"),
            )

        try:
            console.print(prompt, end="")
            user_input = input().strip()
        except EOFError:
            console.print("\n:wave:  [bold cyan]Goodbye![/]")
            break
        except KeyboardInterrupt:
            console.print("\n:wave:  [bold cyan]Goodbye![/]")
            break

        if not user_input:
            continue

        # ── Handle commands ──
        if user_input.startswith("/"):
            cmd = user_input.lower()
            if cmd in ("/single", "/s"):
                mode = "single"
                console.print("  → [bold cyan]SINGLE[/] mode — each query is isolated.")
            elif cmd in ("/history", "/h"):
                mode = "history"
                console.print("  → [bold yellow]HISTORY[/] mode — conversation memory enabled.")
            elif cmd in ("/clear", "/c"):
                chat_history = []
                console.print("  → [green]Conversation history cleared.[/]")
            elif cmd in ("/help", "/?"):
                _help_text()
            elif cmd in ("/quit", "/q", "/exit"):
                console.print(":wave:  [bold cyan]Goodbye![/]")
                break
            else:
                console.print(f"  [yellow]Unknown command:[/] {user_input}")
            continue

        # ── Build enriched query (history mode) ──
        if mode == "history" and chat_history:
            context = "\n\nPrevious conversation:\n"
            for msg in chat_history[-6:]:
                role = "User" if isinstance(msg, HumanMessage) else "Assistant"
                content = msg.content[:300]
                context += f"{role}: {content}\n"
            enriched_query = context + "\nCurrent question: " + user_input
        else:
            enriched_query = user_input

        initial_state: AgentState = {
            "messages": [HumanMessage(content=enriched_query)],
            "original_query": user_input,
            "sub_queries": [],
            "current_sub_idx": 0,
            "retrieval_attempts": 0,
            "current_chunks": [],
            "validated_chunks": [],
            "final_answer": "",
            "status": "specific",
        }

        # ── Run graph with a spinner ──
        spinner = Spinner("dots", text="Thinking…", style="cyan")
        console.print()
        try:
            with Live(spinner, refresh_per_second=12, console=console, transient=True):
                result = graph.invoke(initial_state, {"recursion_limit": 30})
        except KeyboardInterrupt:
            console.print("  [yellow]⚠️  Interrupted.[/]")
            continue
        except Exception as e:
            console.print(f"  [red]❌ Error:[/] {e}")
            continue

        answer = result.get("final_answer", "(no answer produced)")
        status = result.get("status", "?")

        # ── Render answer as rich Markdown ──
        console.print()
        md = Markdown(answer, code_theme="monokai", inline_code_theme="monokai")
        console.print(
            Panel(md, border_style="bright_cyan", box=box.ROUNDED,
                  title="Assistant", title_align="left", padding=(1, 2))
        )

        # ── Status line ──
        n_chunks = len(result.get("validated_chunks", []))
        n_subs = len(result.get("sub_queries", []))

        if status == "out_of_scope":
            console.print("  [bold yellow]⚠ out-of-scope[/]")
        elif status == "complex" and n_subs > 1:
            console.print(f"  [dim]decomposed → {n_subs} sub-queries  ·  {n_chunks} chunks[/]")
        elif n_chunks > 0:
            console.print(f"  [dim]retrieved {n_chunks} chunks[/]")
        else:
            console.print("  [dim]no chunks used[/]")

        console.print()

        # ── Update history ──
        if mode == "history":
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=answer))
            if len(chat_history) > 20:
                chat_history = chat_history[-20:]


if __name__ == "__main__":
    run_chat()
