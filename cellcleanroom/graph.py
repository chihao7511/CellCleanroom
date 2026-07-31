"""Atlas genealogy graph construction."""

from __future__ import annotations

from dataclasses import dataclass

from .records import ACCESSION_FIELDS, DatasetRecord, normalize_accession
from .risk import RiskCall


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    node_type: str
    label: str


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    edge_type: str
    evidence: str


def build_genealogy_graph(
    records: list[DatasetRecord],
    risk_calls: list[RiskCall] | None = None,
) -> tuple[list[GraphNode], list[GraphEdge]]:
    """Build a lightweight genealogy graph from records and risk evidence."""

    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []

    for record in records:
        record_node = _record_node_id(record)
        nodes[record_node] = GraphNode(record_node, record.role or "dataset", record.dataset_name)

        if record.model_name:
            model_node = f"model:{record.model_name}:{record.model_version or 'unknown'}"
            nodes[model_node] = GraphNode(model_node, "model", record.model_name)
            edges.append(GraphEdge(record_node, model_node, "belongs_to_model", "model_name"))

        for field_name in ACCESSION_FIELDS:
            value = normalize_accession(getattr(record, field_name, ""))
            if not value:
                continue
            accession_node = f"{field_name}:{value}"
            nodes[accession_node] = GraphNode(accession_node, field_name, value)
            edges.append(GraphEdge(record_node, accession_node, "has_identifier", field_name))

    for call in risk_calls or []:
        if call.risk not in {"exact", "likely", "possible"}:
            continue
        edges.append(
            GraphEdge(
                f"record:{call.left_id}",
                f"record:{call.right_id}",
                f"{call.risk}_overlap",
                ",".join(call.matched_fields),
            )
        )

    return sorted(nodes.values(), key=lambda node: node.node_id), edges


def _record_node_id(record: DatasetRecord) -> str:
    return f"record:{record.record_id}"


def graph_to_tsv(nodes: list[GraphNode], edges: list[GraphEdge]) -> tuple[str, str]:
    """Return node and edge TSV strings."""

    node_lines = ["node_id\tnode_type\tlabel"]
    for node in nodes:
        node_lines.append(f"{node.node_id}\t{node.node_type}\t{node.label}")

    edge_lines = ["source\ttarget\tedge_type\tevidence"]
    for edge in edges:
        edge_lines.append(f"{edge.source}\t{edge.target}\t{edge.edge_type}\t{edge.evidence}")

    return "\n".join(node_lines) + "\n", "\n".join(edge_lines) + "\n"

