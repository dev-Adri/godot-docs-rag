#!/usr/bin/env python3
"""
2D Visualization of Godot Docs Embedding Chunks
===============================================
Loads the ChromaDB collection, reduces embeddings to 2D via UMAP,
and renders an interactive scatter plot. Each point is a chunk —
hover to see its title, source file, section path, and chunk index.

Output: an interactive HTML file (`embeddings_viz.html`) and a PNG fallback.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
import numpy as np
import plotly.graph_objects as go
import umap

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
EMBEDDINGS_DIR   = Path("./embeddings")
CHROMA_COLLECTION = "godot_docs"

OUT_HTML = Path("./embeddings_viz.html")
OUT_PNG  = Path("./embeddings_viz.png")

UMAP_N_NEIGHBORS  = 15
UMAP_MIN_DIST     = 0.1
UMAP_METRIC       = "cosine"
UMAP_RANDOM_STATE = 42

MAX_POINTS  = 15_000   # cap for performance; adjust if needed

# ---------------------------------------------------------------------------
# Load ChromaDB
# ---------------------------------------------------------------------------
print(f"Loading ChromaDB from {EMBEDDINGS_DIR.resolve()} …")
client = chromadb.PersistentClient(path=str(EMBEDDINGS_DIR.resolve()))
collection = client.get_collection(CHROMA_COLLECTION)

total = collection.count()
print(f"Collection `{CHROMA_COLLECTION}` has {total:,} chunks.")

# Fetch all embeddings + metadata in one shot
limit = min(total, MAX_POINTS)
print(f"Fetching {limit:,} chunks (capped at {MAX_POINTS}) …")
result = collection.get(limit=limit, include=["embeddings", "metadatas", "documents"])

embeddings = np.array(result["embeddings"])          # shape (N, 384)
metadatas  = result["metadatas"]
documents  = result["documents"]

print(f"Embeddings shape: {embeddings.shape}")

# ---------------------------------------------------------------------------
# Dimensionality reduction (UMAP)
# ---------------------------------------------------------------------------
print("Reducing to 2D with UMAP …")
umap_kw = {
    "n_neighbors": UMAP_N_NEIGHBORS,
    "min_dist": UMAP_MIN_DIST,
    "metric": UMAP_METRIC,
    "random_state": UMAP_RANDOM_STATE,
    "verbose": False,
    "low_memory": False,
    "n_jobs": 1,
}
reducer = umap.UMAP(n_components=2, **umap_kw)
coords_2d = reducer.fit_transform(embeddings)        # (N, 2)
print(f"2D coordinates ready: {coords_2d.shape}")

# ---------------------------------------------------------------------------
# Build hover-friendly metadata
# ---------------------------------------------------------------------------
titles        = [m.get("title", "").strip() or "(no title)" for m in metadatas]
source_files  = [m.get("source_file", "?") for m in metadatas]
section_paths = [m.get("section_path", "?") for m in metadatas]
chunk_idxs    = [m.get("chunk_index", 0) for m in metadatas]
levels        = [m.get("level", 0) for m in metadatas]
token_counts  = [m.get("token_count", 0) for m in metadatas]

# Truncate text preview for hover tooltip
text_previews = []
for doc in documents:
    preview = doc[:120].replace("\n", " ").strip()
    text_previews.append(preview)

# ---------------------------------------------------------------------------
# Plotly interactive scatter
# ---------------------------------------------------------------------------
print("Building Plotly figure …")

# Color by heading level (depth)
hover_template = (
    "<b>%{customdata[0]}</b><br>"
    "File: %{customdata[1]}<br>"
    "Path: %{customdata[2]}<br>"
    "Chunk #%{customdata[3]} | Lvl %{customdata[4]} | %{customdata[5]} tokens<br>"
    "<i>%{customdata[6]}</i>"
    "<extra></extra>"
)

fig = go.Figure()

# We'll split into traces by level for a discrete colour scale
for lvl in sorted(set(levels)):
    mask = np.array(levels) == lvl
    if not mask.any():
        continue
    fig.add_trace(go.Scatter(
        x=coords_2d[mask, 0],
        y=coords_2d[mask, 1],
        mode="markers",
        marker={"size": 4, "opacity": 0.65},
        name=f"Level {lvl}",
        customdata=np.column_stack([
            np.array(titles)[mask],
            np.array(source_files)[mask],
            np.array(section_paths)[mask],
            np.array(chunk_idxs, dtype=str)[mask],
            np.array(levels, dtype=str)[mask],
            np.array(token_counts, dtype=str)[mask],
            np.array(text_previews)[mask],
        ]),
        hovertemplate=hover_template,
    ))

fig.update_layout(
    title=f"Godot Docs Embeddings — 2D UMAP Projection ({len(coords_2d):,} chunks)",
    xaxis_title="UMAP 1",
    yaxis_title="UMAP 2",
    legend_title="Heading depth",
    template="plotly_dark",
    width=1400,
    height=900,
    hoverlabel={"bgcolor": "#1a1a2e", "font_size": 12},
)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
print(f"Writing {OUT_HTML} …")
fig.write_html(OUT_HTML, include_plotlyjs="cdn")

print(f"Writing {OUT_PNG} (static) …")
fig.write_image(OUT_PNG, width=1400, height=900, scale=2)

print("Done!")
print(f"  Interactive HTML : {OUT_HTML.resolve()}")
print(f"  Static PNG       : {OUT_PNG.resolve()}")
