"""Build a genealogy graph from benchmark and corpus metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

from .audit import audit
from .graph import build_genealogy_graph, graph_to_tsv
from .io import load_records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks_csv")
    parser.add_argument("corpora_csv")
    parser.add_argument("--out-dir", default="cellcleanroom_graph")
    args = parser.parse_args(argv)

    records = load_records(args.benchmarks_csv) + load_records(args.corpora_csv)
    calls = audit(args.benchmarks_csv, args.corpora_csv)
    nodes, edges = build_genealogy_graph(records, calls)
    nodes_tsv, edges_tsv = graph_to_tsv(nodes, edges)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "nodes.tsv").write_text(nodes_tsv, encoding="utf-8")
    (out_dir / "edges.tsv").write_text(edges_tsv, encoding="utf-8")
    print(f"Wrote {len(nodes)} nodes and {len(edges)} edges to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

