#!/usr/bin/env python3
"""
LangGraph Diagram Generator
===========================
Exports the agent architecture graph in three formats:
  1. ASCII art – terminal friendly
  2. Mermaid markdown – copy/paste into README/REPORT
  3. PNG image – standalone diagram for the report
"""

from pathlib import Path

from inference import graph

OUTPUT_DIR = Path("./")

# ── 1. ASCII ─────────────────────────────────────────────────────────
ascii_text = graph.get_graph().draw_ascii()
ascii_path = OUTPUT_DIR / "graph_ascii.txt"
ascii_path.write_text(ascii_text)
print(f"📝 ASCII graph  → {ascii_path.resolve()}")

# ── 2. Mermaid (Markdown) ────────────────────────────────────────────
mermaid_text = graph.get_graph().draw_mermaid()
mermaid_path = OUTPUT_DIR / "graph_mermaid.md"
mermaid_path.write_text("```mermaid\n" + mermaid_text + "\n```")
print(f"📝 Mermaid MD   → {mermaid_path.resolve()}")

# ── 3. PNG ───────────────────────────────────────────────────────────
png_bytes = graph.get_graph().draw_mermaid_png()
png_path = OUTPUT_DIR / "graph_diagram.png"
png_path.write_bytes(png_bytes)
print(f"🖼️  PNG diagram  → {png_path.resolve()} ({len(png_bytes)/1024:.0f} KB)")

print("\nDone — all three formats generated.")
