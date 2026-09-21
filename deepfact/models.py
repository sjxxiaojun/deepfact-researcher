"""Data models for DeepFact Researcher multi-agent consensus pipeline."""

from __future__ import annotations
from enum import Enum
import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, ConfigDict


class AlignmentVerdict(str, Enum):
    """Alignment verdict of a source passage relative to an atomic claim."""
    SUPPORT = "SUPPORT"
    CONTRADICT = "CONTRADICT"
    NEUTRAL = "NEUTRAL"


class ClaimStatus(str, Enum):
    """Final confidence classification of an atomic claim."""
    VERIFIED = "VERIFIED"
    DISPUTED = "DISPUTED"
    UNVERIFIED = "UNVERIFIED"


class SourceDocument(BaseModel):
    """Represents an external evidence source document with credibility weight."""
    model_config = ConfigDict(frozen=False)

    source_id: str = Field(description="Unique source identifier, e.g. SRC-01")
    title: str = Field(description="Title of the paper, article, or release")
    domain: str = Field(description="Publishing domain or venue authority")
    url_or_ref: str = Field(description="URL or academic citation reference")
    credibility_weight: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Domain authoritativeness weight in [0.0, 1.0]"
    )
    publish_date: str = Field(description="Publication or audit date")
    passages: List[str] = Field(default_factory=list, description="Extracted relevant text passages")


class ResearchPlan(BaseModel):
    """Decomposition plan produced by the PlannerAgent."""
    model_config = ConfigDict(frozen=False)

    topic: str = Field(description="Central research topic or user query")
    sub_questions: List[str] = Field(
        default_factory=list,
        description="Decomposed atomic sub-questions"
    )
    search_queries: List[str] = Field(
        default_factory=list,
        description="Targeted search query strings for retrieval"
    )
    target_entities: List[str] = Field(
        default_factory=list,
        description="Core entities identified for tracking"
    )


class ClaimVerificationCell(BaseModel):
    """A single cell in the N x M Claim-by-Source cross-verification matrix."""
    model_config = ConfigDict(frozen=False)

    claim_id: str = Field(description="Identifier of the claim being verified")
    source_id: str = Field(description="Identifier of the source document")
    verdict: AlignmentVerdict = Field(description="SUPPORT, CONTRADICT, or NEUTRAL")
    evidence_quote: str = Field(default="", description="Verbatim evidence snippet")
    relevance_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Relevance of the snippet to the claim"
    )


class ScoringMetrics(BaseModel):
    """Detailed mathematical scoring breakdown for transparency."""
    supporting_mass: float = Field(description="Sum of weight * relevance for supporting sources")
    contradicting_mass: float = Field(description="Sum of weight * relevance for contradicting sources")
    base_ratio: float = Field(description="R_k base confidence ratio with Laplace smoothing")
    diversity_multiplier: float = Field(description="D_k corroboration diversity factor")
    contradiction_penalty: float = Field(description="Penalty multiplier applied when contradictions exist")
    confidence_score: float = Field(description="Final composite truth score T_k in [0.0, 1.0]")


class AtomicClaim(BaseModel):
    """An atomic factual claim extracted and cross-verified across sources."""
    model_config = ConfigDict(frozen=False)

    claim_id: str = Field(description="Unique claim identifier, e.g. CLM-01")
    statement: str = Field(description="Precise atomic factual proposition")
    category: str = Field(default="general", description="Thematic category or sub-question tag")
    confidence_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Calculated composite truth confidence score T_k"
    )
    status: ClaimStatus = Field(
        default=ClaimStatus.UNVERIFIED,
        description="Categorical verification status"
    )
    supporting_sources: List[str] = Field(
        default_factory=list,
        description="List of source_ids that support this claim"
    )
    contradicting_sources: List[str] = Field(
        default_factory=list,
        description="List of source_ids that contradict this claim"
    )
    evidence_cells: List[ClaimVerificationCell] = Field(
        default_factory=list,
        description="Cross-verification evaluation cells for this claim"
    )
    metrics: Optional[ScoringMetrics] = Field(
        default=None,
        description="Detailed scoring math breakdown"
    )


class CrossVerificationResult(BaseModel):
    """Matrix result containing claims, sources, and full N x M verification grid."""
    model_config = ConfigDict(frozen=False)

    claims: List[AtomicClaim] = Field(default_factory=list)
    sources: List[SourceDocument] = Field(default_factory=list)
    matrix: List[ClaimVerificationCell] = Field(default_factory=list)

    def get_cell(self, claim_id: str, source_id: str) -> Optional[ClaimVerificationCell]:
        """Look up cell for given claim and source."""
        for cell in self.matrix:
            if cell.claim_id == claim_id and cell.source_id == source_id:
                return cell
        return None


class DAGNode(BaseModel):
    """Node in the citation directed acyclic graph."""
    id: str
    type: str  # "source" | "claim" | "synthesis_section"
    label: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DAGEdge(BaseModel):
    """Directed edge representing support, contradiction, or citation link."""
    source: str
    target: str
    relation: str  # "SUPPORT" | "CONTRADICT" | "CITED_IN" | "NEUTRAL"
    weight: float = 1.0


class CitationDAG(BaseModel):
    """Structured multi-tier citation directed acyclic graph."""
    nodes: List[DAGNode] = Field(default_factory=list)
    edges: List[DAGEdge] = Field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert DAG to dictionary representation."""
        return {
            "nodes": [n.model_dump() for n in self.nodes],
            "edges": [e.model_dump() for e in self.edges],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize DAG to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_mermaid(self) -> str:
        """Render DAG into Mermaid diagram format."""
        lines = ["graph LR"]

        # Subgraphs
        sources = [n for n in self.nodes if n.type == "source"]
        claims = [n for n in self.nodes if n.type == "claim"]
        sections = [n for n in self.nodes if n.type == "synthesis_section"]

        if sources:
            lines.append('    subgraph Sources ["1. Evidence Sources"]')
            for s in sources:
                cred = s.metadata.get("credibility", 0.0)
                safe_label = s.label.replace('"', "'")
                lines.append(f'        {s.id}["{safe_label}<br/>(Cred: {cred:.2f})"]')
            lines.append("    end")

        if claims:
            lines.append('    subgraph Claims ["2. Extracted Claims & Verification"]')
            for c in claims:
                score = c.metadata.get("confidence", 0.0)
                status = c.metadata.get("status", "UNVERIFIED")
                style_class = status.lower()
                safe_label = c.label.replace('"', "'")
                lines.append(f'        {c.id}["{safe_label}<br/>[{score:.2f} - {status}]"]:::{style_class}')
            lines.append("    end")

        if sections:
            lines.append('    subgraph Report ["3. Synthesized Research Report"]')
            for sec in sections:
                safe_label = sec.label.replace('"', "'")
                lines.append(f'        {sec.id}["{safe_label}"]')
            lines.append("    end")

        # Edges
        lines.append("")
        for e in self.edges:
            if e.relation == "SUPPORT":
                lines.append(f"    {e.source} -->|Support ({e.weight:.2f})| {e.target}")
            elif e.relation == "CONTRADICT":
                lines.append(f"    {e.source} -.->|Contradict ({e.weight:.2f})| {e.target}")
            elif e.relation == "CITED_IN":
                lines.append(f"    {e.source} ==> {e.target}")
            else:
                lines.append(f"    {e.source} --> {e.target}")

        # Styles
        lines.append("")
        lines.append("    classDef verified fill:#d4edda,stroke:#28a745,stroke-width:2px,color:#155724;")
        lines.append("    classDef disputed fill:#fff3cd,stroke:#ffc107,stroke-width:2px,color:#856404;")
        lines.append("    classDef unverified fill:#f8d7da,stroke:#dc3545,stroke-width:2px,color:#721c24;")

        return "\n".join(lines)


class ResearchReport(BaseModel):
    """Final synthesized research dossier with structured citations and DAG."""
    model_config = ConfigDict(frozen=False)

    title: str
    topic: str
    summary: str
    sections: List[Dict[str, Any]] = Field(default_factory=list)
    markdown: str
    verification_result: CrossVerificationResult
    dag: CitationDAG
