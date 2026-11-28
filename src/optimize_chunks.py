#!/usr/bin/env python3
"""
Chunk Size / Overlap Optimizer
===============================
Sweeps (chunk_size, overlap) pairs, re-embeds the Godot docs for each,
and measures retrieval quality against a set of hold-out queries.

Metrics:
  hit@k    — did the correct source file appear in the top-k results?
  MRR      — mean reciprocal rank of the correct file
  coverage — % of queries that found at least one matching chunk

Output:
  chunk_sweep_results.csv — table of all experiments
  chunk_sweep.png    — heatmap of best configurations
  chunk_sweep.html   — interactive plotly version
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import time
from collections.abc import Iterator
from pathlib import Path

import chromadb
import numpy as np
import plotly.graph_objects as go
import tiktoken
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DOCS_DIR          = Path("./godot-docs")
EMBEDDINGS_DIR    = Path("./embeddings_sweep")   # scratch dir, wiped each run
CHROMA_COLLECTION_BASE = "godot_sweep"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOKENIZER       = "cl100k_base"

# Sweep ranges
CHUNK_SIZES  = [128, 192, 256, 320, 384, 448, 512]
OVERLAPS     = [0, 32, 64, 96, 128]

TOP_K        = 5       # measure hit@1, hit@3, hit@5
MAX_FILES    = 200     # limit files for speed (None = all)

RST_EXTENSIONS = {".rst"}
SKIP_DIRS = {".git", "_templates", "_static", "_build", "venv", "__pycache__"}

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("sweep")
log.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# 1. Prepare test queries (auto-extracted from doc structure)
# ---------------------------------------------------------------------------

def extract_test_queries(docs_root: Path, max_queries: int = 50) -> list[dict]:
    """
    Walk the repo and extract section titles as test queries.
    Each query's "expected file" is its own source file.
    This measures self-retrieval: can the system find the right file
    when asked about its own topic?

    Also adds a few hand-crafted queries for good measure.
    """
    queries: list[dict] = []
    rst_files = sorted(docs_root.rglob("*.rst"))

    # Collect one query per file from its first meaningful heading
    for rst_path in rst_files:
        if any(p.name in SKIP_DIRS for p in rst_path.relative_to(docs_root).parents):
            continue
        try:
            text = rst_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            log.debug("Skipping %s: %s", rst_path, exc)
            continue

        # Grab the first section heading (title on its own line + underline)
        lines = text.splitlines()
        for i, line in enumerate(lines):
            stripped = line.strip()
            if (stripped and i + 1 < len(lines)
                    and set(lines[i + 1].strip()) <= {"=", "-", "~", "^", "'", '"'}
                    and len(lines[i + 1].strip()) >= len(stripped) > 3):
                queries.append({
                    "query": stripped,
                    "expected_file": str(rst_path.relative_to(docs_root)),
                })
                break

        if len(queries) >= max_queries:
            break

    # Add a few hand-crafted diverse queries
    hand_crafted = [
        {"query": "How do I create a 2D sprite in Godot?",
         "expected_file": "getting_started/first_2d_game/index.rst"},
        {"query": "How does the Godot physics engine work?",
         "expected_file": "tutorials/physics/index.rst"},
        {"query": "What is GDScript and how do I use it?",
         "expected_file": "tutorials/scripting/gdscript/index.rst"},
        {"query": "How do I use signals in Godot?",
         "expected_file": "getting_started/step_by_step/scripting_first_script.rst"},
        {"query": "How to make a 3D game in Godot?",
         "expected_file": "getting_started/first_3d_game/index.rst"},
        {"query": "How do I export my Godot project?",
         "expected_file": "tutorials/export/index.rst"},
        {"query": "Godot shader language tutorial",
         "expected_file": "tutorials/shaders/index.rst"},
        {"query": "How to use TileMaps in Godot 2D?",
         "expected_file": "tutorials/2d/using_tilemaps.rst"},
        {"query": "How do I set up input mapping?",
         "expected_file": "tutorials/inputs/input_example.rst"},
        {"query": "What's new in Godot 4?",
         "expected_file": "about/list_of_features.rst"},
    ]
    queries.extend(hand_crafted)

    # Keep only queries whose expected file exists in the repo
    valid = [q for q in queries if (docs_root / q["expected_file"]).exists()]
    log.info("Prepared %d test queries (%d auto + %d hand-crafted)",
             len(valid),
             len(valid) - len(hand_crafted),
             len([q for q in valid if q in hand_crafted]))
    return valid


# ---------------------------------------------------------------------------
# 2. RST parser + chunker (same as ingestion, parameterized)
# ---------------------------------------------------------------------------

RST_SECTION_RE = re.compile(r"^(={3,}|-{3,}|~{3,}|\^{3,}|'{3,}|\"{3,})\s*$")
INLINE_ROLE_RE = re.compile(r":[a-zA-Z_]+:`[^`]*`")
INLINE_SUBST_RE = re.compile(r"\|[^|]+\|")
RST_COMMENT_RE  = re.compile(r"^\s*\.\.\s.*")
RST_DIRECTIVE_RE = re.compile(
    r"^\s*\.\.\s+(code-block|image|figure|note|warning|tip"
    r"|important|seealso|container|admonition|raw|toctree|include"
    r"|csv-table|list-table|contents|replace|math|only"
    r"|versionadded|versionchanged|deprecated|class|method|function"
    r"|attribute|rubric|index|tabs|tab)\b"
)
RST_LINK_LINE_RE = re.compile(r"^\s*\.\.\s+_")


def _clean(line: str) -> str:
    line = INLINE_ROLE_RE.sub("", line)
    line = INLINE_SUBST_RE.sub("", line)
    line = re.sub(r"^[\*\-\+]\s+", "", line)
    line = re.sub(r"^\d+\.\s+", "", line)
    return line.strip()


def _resolve_section_char(char: str) -> int:
    order = {"=": 1, "-": 2, "~": 3, "^": 4, "'": 5, '"': 6}
    return order.get(char, 99)


def parse_rst(path: Path, docs_root: Path) -> list[dict]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    lines = raw.splitlines()
    sections: list[dict] = []
    breadcrumbs: list[str] = []
    level_stack: list[int] = []
    current_title = ""
    current_body: list[str] = []

    def flush():
        nonlocal current_title, current_body
        body = "\n".join(current_body).strip()
        body = re.sub(r"\n{3,}", "\n\n", body)
        if body or current_title:
            sections.append({
                "title": current_title,
                "level": len(breadcrumbs),
                "text": body,
                "source_file": str(path.relative_to(docs_root)),
                "section_path": " > ".join(breadcrumbs) if breadcrumbs else "(top)",
            })
        current_body.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if i + 1 < len(lines):
            next_line = lines[i + 1]
            match_next = RST_SECTION_RE.match(next_line)
            if match_next and len(next_line.strip()) >= len(line.strip()) and line.strip():
                flush()
                heading_text = _clean(line)
                adorn_char = next_line.strip()[0]
                level_prec = _resolve_section_char(adorn_char)
                while level_stack and level_stack[-1] >= level_prec:
                    level_stack.pop()
                    if breadcrumbs:
                        breadcrumbs.pop()
                breadcrumbs.append(heading_text)
                level_stack.append(level_prec)
                current_title = heading_text
                i += 2
                continue
        if not line.strip() or RST_COMMENT_RE.match(line) or RST_LINK_LINE_RE.match(line):
            i += 1
            continue
        if RST_DIRECTIVE_RE.match(line):
            i += 1
            continue
        cleaned = _clean(line)
        if cleaned:
            current_body.append(cleaned)
        i += 1
    flush()
    return sections


def chunk_section(section: dict, tokenizer, chunk_size: int, overlap: int) -> Iterator[dict]:
    text = section["text"]
    if not text.strip():
        return
    tokens = tokenizer.encode(text)
    total = len(tokens)
    start, idx = 0, 0
    while start < total:
        end = min(start + chunk_size, total)
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)
        text_hash = hashlib.sha256(chunk_text.encode()).hexdigest()[:16]
        uid = hashlib.sha256(
            f"{section['source_file']}|{section['title']}|{idx}|{text_hash}".encode()
        ).hexdigest()
        yield {
            "chunk_id": uid,
            "chunk_index": idx,
            "token_count": len(chunk_tokens),
            "source_file": section["source_file"],
            "title": section["title"],
            "section_path": section["section_path"],
            "level": section["level"],
            "text": chunk_text,
        }
        idx += 1
        start += chunk_size - overlap
        if end == total:
            break


# ---------------------------------------------------------------------------
# 3. Evaluate one (chunk_size, overlap) configuration
# ---------------------------------------------------------------------------

def evaluate_config(
    chunk_size: int,
    overlap: int,
    test_queries: list[dict],
    embed_model: SentenceTransformer,
    tokenizer,
    rst_files: list[Path],
) -> dict:
    """Build a ChromaDB with this config and measure retrieval on test_queries."""
    t0 = time.time()

    # Parse + chunk all docs
    all_chunks: list[dict] = []
    total_tokens = 0
    total_chunks = 0
    for rst_path in rst_files:
        for sec in parse_rst(rst_path, DOCS_DIR):
            for ch in chunk_section(sec, tokenizer, chunk_size, overlap):
                all_chunks.append(ch)
                total_tokens += ch["token_count"]
                total_chunks += 1

    log.info("  chunks=%s/%s  total_tokens=%s  chunk_secs=%.1f",
             chunk_size, overlap, total_chunks, time.time() - t0)

    if not all_chunks:
        return {"chunk_size": chunk_size, "overlap": overlap, "error": "no chunks"}

    # Embed
    t_emb = time.time()
    texts = [c["text"] for c in all_chunks]
    embeddings = embed_model.encode(texts, show_progress_bar=False, batch_size=128,
                                     normalize_embeddings=True)
    log.info("  embed_secs=%.1f", time.time() - t_emb)

    # ChromaDB (ephemeral in-memory — no file-lock issues)
    t_db = time.time()
    coll_name = f"{CHROMA_COLLECTION_BASE}_{chunk_size}_{overlap}"
    client = chromadb.Client()
    with contextlib.suppress(Exception):
        client.delete_collection(coll_name)
    collection = client.create_collection(name=coll_name)

    # Batch insert
    BATCH = 5000
    for i in range(0, len(all_chunks), BATCH):
        batch = all_chunks[i:i + BATCH]
        emb_batch = embeddings[i:i + BATCH].tolist()
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=emb_batch,
            metadatas=[{"source_file": c["source_file"], "title": c["title"]} for c in batch],
            documents=[c["text"] for c in batch],
        )
    log.info("  db_secs=%.1f", time.time() - t_db)

    # ── Run test queries ──
    hits_at: dict[int, int] = {1: 0, 3: 0, 5: 0}
    reciprocal_ranks: list[float] = []
    found_any = 0

    for q in test_queries:
        expected = q["expected_file"]
        results = collection.query(query_texts=[q["query"]], n_results=TOP_K)
        meta_list = (results.get("metadatas") or [[]])[0]

        # Check if expected file appears in top-k
        ranks = [
            i + 1
            for i, m in enumerate(meta_list)
            if m and m.get("source_file") == expected
        ]
        if ranks:
            found_any += 1
            rr = 1.0 / ranks[0]
            reciprocal_ranks.append(rr)
            for k in [1, 3, 5]:
                if ranks[0] <= k:
                    hits_at[k] += 1
        else:
            reciprocal_ranks.append(0.0)

    n = len(test_queries)
    metrics = {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "total_chunks": total_chunks,
        "total_tokens": total_tokens,
        "hit@1": round(hits_at[1] / n, 4),
        "hit@3": round(hits_at[3] / n, 4),
        "hit@5": round(hits_at[5] / n, 4),
        "mrr": round(np.mean(reciprocal_ranks), 4),
        "coverage": round(found_any / n, 4),
        "elapsed_secs": round(time.time() - t0, 1),
    }
    log.info("  hit@1=%.3f  hit@5=%.3f  mrr=%.3f  coverage=%.3f",
             metrics["hit@1"], metrics["hit@5"], metrics["mrr"], metrics["coverage"])

    return metrics


# ---------------------------------------------------------------------------
# 4. Main sweep
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("Loading tokenizer + embedding model …")
    tokenizer = tiktoken.get_encoding(TOKENIZER)
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    # Collect RST files
    rst_files = sorted(DOCS_DIR.rglob("*.rst"))
    rst_files = [f for f in rst_files
                 if not any(p.name in SKIP_DIRS for p in f.relative_to(DOCS_DIR).parents)]
    if MAX_FILES:
        rst_files = rst_files[:MAX_FILES]
    log.info("Using %d .rst files", len(rst_files))

    # Extract test queries
    test_queries = extract_test_queries(DOCS_DIR, max_queries=60)
    log.info("Evaluating with %d test queries …", len(test_queries))

    # Sweep
    results: list[dict] = []
    valid_configs = sum(1 for c in CHUNK_SIZES for o in OVERLAPS if o < c)
    log.info("Starting sweep: %d chunk_sizes × %d overlaps = %d valid configs",
             len(CHUNK_SIZES), len(OVERLAPS), valid_configs)

    run = 0
    for cs in CHUNK_SIZES:
        for ov in OVERLAPS:
            if ov >= cs:
                continue  # overlap can't be >= chunk size
            run += 1
            valid_configs = sum(1 for c in CHUNK_SIZES for o in OVERLAPS if o < c)
            log.info("[%d/%d] chunk_size=%d overlap=%d", run, valid_configs, cs, ov)
            metrics = evaluate_config(cs, ov, test_queries, embed_model, tokenizer, rst_files)
            results.append(metrics)

    # ── Save CSV ──
    import csv
    csv_path = Path("./chunk_sweep_results.csv")
    fieldnames = ["chunk_size", "overlap", "total_chunks", "total_tokens",
                  "hit@1", "hit@3", "hit@5", "mrr", "coverage", "elapsed_secs"]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fieldnames})
    log.info("Saved %s", csv_path.resolve())

    # ── Print summary ──
    print("\n" + "=" * 80)
    print("TOP CONFIGURATIONS (by hit@5)")
    print("=" * 80)
    sorted_results = sorted(results, key=lambda r: r["hit@5"], reverse=True)
    header = f"{'chunk':>6} {'ov':>4}  {'hit@1':>7} {'hit@3':>7} {'hit@5':>7} {'mrr':>7} {'cov':>7} {'chunks':>7} {'secs':>7}"
    print(header)
    print("-" * len(header))
    for r in sorted_results[:15]:
        print(f"{r['chunk_size']:>6} {r['overlap']:>4}  "
              f"{r['hit@1']:>7.3f} {r['hit@3']:>7.3f} {r['hit@5']:>7.3f} "
              f"{r['mrr']:>7.3f} {r['coverage']:>7.3f} {r['total_chunks']:>7} {r['elapsed_secs']:>7.1f}")

    best = sorted_results[0]
    print(f"\n  ▶ Best: chunk_size={best['chunk_size']}, overlap={best['overlap']}  "
          f"→ hit@5={best['hit@5']:.3f}, MRR={best['mrr']:.3f}")

    # ── Plot heatmap ──
    _plot_heatmap(sorted_results)


def _plot_heatmap(results: list[dict]) -> None:
    """Plot hit@5 as a heatmap over chunk_size × overlap."""
    # Build matrix
    cs_vals = sorted({r["chunk_size"] for r in results})
    ov_vals = sorted({r["overlap"] for r in results})

    matrix = np.full((len(ov_vals), len(cs_vals)), np.nan)
    annot = np.full((len(ov_vals), len(cs_vals)), "", dtype=object)

    for r in results:
        ci = cs_vals.index(r["chunk_size"])
        oi = ov_vals.index(r["overlap"])
        matrix[oi, ci] = r["hit@5"]
        annot[oi, ci] = f"h5={r['hit@5']:.3f}<br>mrr={r['mrr']:.3f}<br>chunks={r['total_chunks']}"

    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=cs_vals,
        y=ov_vals,
        colorscale="Viridis",
        text=annot,
        texttemplate="%{z:.3f}",
        textfont={"size": 12},
        hoverinfo="text",
        colorbar={"title": "hit@5"},
    ))

    fig.update_layout(
        title="Chunk Size vs Overlap — Retrieval Quality (hit@5)",
        xaxis_title="Chunk Size (tokens)",
        yaxis_title="Overlap (tokens)",
        template="plotly_dark",
        width=900,
        height=500,
    )

    # HTML
    html_path = Path("./chunk_sweep.html")
    fig.write_html(html_path, include_plotlyjs="cdn")
    log.info("Saved %s", html_path.resolve())

    # PNG
    png_path = Path("./chunk_sweep.png")
    fig.write_image(png_path, width=900, height=500, scale=2)
    log.info("Saved %s", png_path.resolve())


if __name__ == "__main__":
    main()
