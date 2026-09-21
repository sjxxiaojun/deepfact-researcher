"""SynthesizerAgent for DeepFact Researcher.

Synthesizes verified claims and multi-source evidence into a structured,
rigorously cited Markdown research dossier and builds the multi-tier Citation DAG.
"""

from typing import Any, Dict, List
from deepfact.graph import CitationDAGBuilder
from deepfact.models import (
    AtomicClaim,
    CitationDAG,
    CrossVerificationResult,
    ResearchPlan,
    ResearchReport,
    SourceDocument,
)


class SynthesizerAgent:
    """Generates cited markdown research briefs and builds citation graphs."""

    def __init__(self, name: str = "SynthesizerAgent"):
        self.name = name

    def synthesize(
        self,
        plan: ResearchPlan,
        sources: List[SourceDocument],
        claims: List[AtomicClaim],
        verification_result: CrossVerificationResult,
    ) -> ResearchReport:
        """Synthesize final research report and citation DAG.

        Args:
            plan: Research plan from PlannerAgent.
            sources: Evidence sources from SearcherAgent.
            claims: Scored atomic claims from FactCheckerAgent.
            verification_result: Complete cross-verification matrix result.

        Returns:
            ResearchReport containing dossier markdown, section breakdown, and CitationDAG.
        """
        sections = self._create_sections(claims)
        dag: CitationDAG = CitationDAGBuilder.build_dag(sources, claims, sections)
        markdown = self._generate_markdown(plan, sources, claims, sections)

        summary = self._generate_executive_summary(claims)

        return ResearchReport(
            title=f"DeepFact Research Dossier: {plan.topic}",
            topic=plan.topic,
            summary=summary,
            sections=sections,
            markdown=markdown,
            verification_result=verification_result,
            dag=dag,
        )

    def _create_sections(self, claims: List[AtomicClaim]) -> List[Dict[str, Any]]:
        """Map verified claims to report sections."""
        # Group claims by category or create distinct thematic sections
        sections = []
        categories = {}
        for c in claims:
            categories.setdefault(c.category, []).append(c.claim_id)

        sec_idx = 1
        for cat, claim_ids in categories.items():
            sections.append(
                {
                    "id": f"SEC-{sec_idx:02d}",
                    "title": f"Section {sec_idx}: {cat}",
                    "category": cat,
                    "cited_claim_ids": claim_ids,
                }
            )
            sec_idx += 1

        if not sections:
            sections.append(
                {
                    "id": "SEC-01",
                    "title": "Section 1: General Findings",
                    "category": "General",
                    "cited_claim_ids": [c.claim_id for c in claims],
                }
            )

        return sections

    def _generate_executive_summary(self, claims: List[AtomicClaim]) -> str:
        """Generate high-level consensus summary."""
        verified = [c for c in claims if c.status.value == "VERIFIED"]
        disputed = [c for c in claims if c.status.value == "DISPUTED"]
        unverified = [c for c in claims if c.status.value == "UNVERIFIED"]

        lines = [
            f"Multi-source cross-verification evaluated {len(claims)} atomic propositions across independent evidence bodies.",
            f"Consensus Audit: {len(verified)} claims VERIFIED by independent corroboration, "
            f"{len(disputed)} claims DISPUTED due to factual contradictions between vendor statements and empirical audits, "
            f"and {len(unverified)} claims UNVERIFIED (insufficient multi-source corroboration).",
        ]
        return " ".join(lines)

    def _generate_markdown(
        self,
        plan: ResearchPlan,
        sources: List[SourceDocument],
        claims: List[AtomicClaim],
        sections: List[Dict[str, Any]],
    ) -> str:
        """Render complete professional markdown research brief."""
        lines = []
        lines.append(f"# DeepFact Research Dossier: {plan.topic}")
        lines.append("")
        lines.append("> **Automated Fact-Checking & Citation Audit Engine**")
        lines.append("> *Multi-Agent Consensus Verification Protocol v1.0*")
        lines.append("")

        # Executive Summary
        lines.append("## Executive Summary")
        lines.append(self._generate_executive_summary(claims))
        lines.append("")

        # Claims Consensus Scorecard
        lines.append("## Truth Verification Scorecard")
        lines.append("| Claim ID | Status | Score | Corroboration | Statement |")
        lines.append("|---|---|---|---|---|")
        for c in claims:
            status_badge = f"**`[{c.status.value}]`**"
            score_str = f"{c.confidence_score * 100:.1f}%"
            sup_str = ",".join(c.supporting_sources) if c.supporting_sources else "None"
            con_str = f" (Contradicted: {','.join(c.contradicting_sources)})" if c.contradicting_sources else ""
            lines.append(f"| {c.claim_id} | {status_badge} | `{score_str}` | {sup_str}{con_str} | {c.statement} |")
        lines.append("")

        # Thematic Sections
        for sec in sections:
            lines.append(f"## {sec['title']}")
            sec_claims = [c for c in claims if c.claim_id in sec["cited_claim_ids"]]
            for c in sec_claims:
                lines.append(f"### Claim {c.claim_id}: {c.statement}")
                status_str = f"**Status**: `{c.status.value}` (Truth Score: {c.confidence_score:.2f})"
                lines.append(status_str)
                lines.append("")

                if c.supporting_sources:
                    lines.append(f"- **Supporting Evidence** (`{', '.join(c.supporting_sources)}`):")
                    for cell in c.evidence_cells:
                        if cell.verdict.value == "SUPPORT" and cell.relevance_score > 0:
                            lines.append(f"  - `[{cell.source_id}]` (Relevance: {cell.relevance_score:.2f}): *\"{cell.evidence_quote}\"*")

                if c.contradicting_sources:
                    lines.append(f"- **Contradicting Evidence / Refutations** (`{', '.join(c.contradicting_sources)}`):")
                    for cell in c.evidence_cells:
                        if cell.verdict.value == "CONTRADICT" and cell.relevance_score > 0:
                            lines.append(f"  - `[{cell.source_id}]` (Relevance: {cell.relevance_score:.2f}): *\"{cell.evidence_quote}\"*")

                if c.metrics:
                    m = c.metrics
                    lines.append("")
                    lines.append(f"  *Scoring Math*: $M^+ = {m.supporting_mass:.2f}$, $M^- = {m.contradicting_mass:.2f}$, "
                                 f"$R_k = {m.base_ratio:.2f}$, $D_k = {m.diversity_multiplier:.2f}$, "
                                 f"Penalty Multiplier = ${m.contradiction_penalty:.2f} \\implies T_k = {m.confidence_score:.2f}$")

                lines.append("")

        # Source Index
        lines.append("## Evidence Source Registry")
        lines.append("| Source ID | Credibility | Venue / Domain | Title | Reference |")
        lines.append("|---|---|---|---|---|")
        for s in sources:
            cred_str = f"{s.credibility_weight:.2f}"
            lines.append(f"| `{s.source_id}` | `{cred_str}` | {s.domain} | {s.title} | [{s.url_or_ref}]({s.url_or_ref}) |")
        lines.append("")

        # Methodology Appendix
        lines.append("## Verification Methodology Appendix")
        lines.append("- **Laplace Smoothed Base Ratio**: $R_k = \\frac{M^+ + \\epsilon}{M^+ + M^- + 2\\epsilon}$, where $\\epsilon=0.05$.")
        lines.append("- **Diversity Corroboration**: $D_k = \\min(1.0, 0.5 + 0.25 \\times |S^+|)$ ensures single-source claims cannot attain verified status.")
        lines.append("- **Contradiction Penalty**: Direct empirical conflict reduces score proportional to contradicting evidence mass.")
        lines.append("- **Classification Gates**: `VERIFIED` requires $T_k \\ge 0.75$, $|S^+| \\ge 2$, and no unresolved strong contradictions.")

        return "\n".join(lines)
