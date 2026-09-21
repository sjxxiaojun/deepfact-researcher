"""Citation DAG Generator for DeepFact Researcher.

Constructs a multi-tier directed acyclic graph connecting:
[Evidence Sources] ──SUPPORT / CONTRADICT──> [Atomic Claims] ──CITED_IN──> [Report Sections]

Supports JSON serialization and Mermaid graph output.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
from deepfact.models import (
    AlignmentVerdict,
    AtomicClaim,
    CitationDAG,
    DAGEdge,
    DAGNode,
    SourceDocument,
)


class CitationDAGBuilder:
    """Constructs and exports multi-tier citation graphs."""

    @staticmethod
    def build_dag(
        sources: List[SourceDocument],
        claims: List[AtomicClaim],
        sections: List[Dict[str, Any]],
    ) -> CitationDAG:
        """Build a complete CitationDAG from sources, claims, and synthesized sections.

        Args:
            sources: List of evidence source documents.
            claims: List of verified atomic claims.
            sections: List of section dicts (id, title, cited_claim_ids).

        Returns:
            CitationDAG instance.
        """
        nodes: List[DAGNode] = []
        edges: List[DAGEdge] = []
        source_map = {s.source_id: s for s in sources}

        # 1. Tier 1 Nodes: Sources
        for s in sources:
            label = s.title if len(s.title) <= 45 else s.title[:42] + "..."
            nodes.append(
                DAGNode(
                    id=s.source_id,
                    type="source",
                    label=f"{s.source_id}: {label}",
                    metadata={
                        "title": s.title,
                        "domain": s.domain,
                        "credibility": s.credibility_weight,
                        "publish_date": s.publish_date,
                    },
                )
            )

        # 2. Tier 2 Nodes: Claims
        for c in claims:
            label = c.statement if len(c.statement) <= 50 else c.statement[:47] + "..."
            nodes.append(
                DAGNode(
                    id=c.claim_id,
                    type="claim",
                    label=f"{c.claim_id}: {label}",
                    metadata={
                        "statement": c.statement,
                        "confidence": c.confidence_score,
                        "status": c.status.value,
                        "category": c.category,
                    },
                )
            )

        # 3. Tier 3 Nodes: Synthesis Sections
        for sec in sections:
            sec_id = sec.get("id", f"SEC-{sec.get('title', '')[:10]}")
            nodes.append(
                DAGNode(
                    id=sec_id,
                    type="synthesis_section",
                    label=sec.get("title", "Section"),
                    metadata={
                        "title": sec.get("title", ""),
                        "category": sec.get("category", ""),
                    },
                )
            )

        # 4. Edges: Sources -> Claims
        for c in claims:
            for cell in c.evidence_cells:
                source = source_map.get(cell.source_id)
                cred = source.credibility_weight if source else 1.0
                weight = round(cred * cell.relevance_score, 2)

                if cell.verdict == AlignmentVerdict.SUPPORT:
                    edges.append(
                        DAGEdge(
                            source=cell.source_id,
                            target=c.claim_id,
                            relation="SUPPORT",
                            weight=weight,
                        )
                    )
                elif cell.verdict == AlignmentVerdict.CONTRADICT:
                    edges.append(
                        DAGEdge(
                            source=cell.source_id,
                            target=c.claim_id,
                            relation="CONTRADICT",
                            weight=weight,
                        )
                    )

        # 5. Edges: Claims -> Sections
        for sec in sections:
            sec_id = sec.get("id")
            for claim_id in sec.get("cited_claim_ids", []):
                edges.append(
                    DAGEdge(
                        source=claim_id,
                        target=sec_id,
                        relation="CITED_IN",
                        weight=1.0,
                    )
                )

        return CitationDAG(nodes=nodes, edges=edges)

    @staticmethod
    def export_json(dag: CitationDAG, filepath: Union[str, Path]) -> str:
        """Export DAG to JSON file.

        Args:
            dag: CitationDAG instance.
            filepath: Destination file path.

        Returns:
            JSON content string written.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = dag.to_json(indent=2)
        path.write_text(content, encoding="utf-8")
        return content

    @staticmethod
    def export_mermaid(dag: CitationDAG, filepath: Union[str, Path]) -> str:
        """Export DAG to Mermaid (.mmd) file.

        Args:
            dag: CitationDAG instance.
            filepath: Destination file path.

        Returns:
            Mermaid diagram content string written.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = dag.to_mermaid()
        path.write_text(content, encoding="utf-8")
        return content
