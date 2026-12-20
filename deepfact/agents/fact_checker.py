"""FactCheckerAgent for DeepFact Researcher.

Extracts candidate atomic claims from documents, builds an N x M cross-verification
matrix across all sources, evaluates alignment verdicts (SUPPORT, CONTRADICT, NEUTRAL),
and applies the mathematical scoring engine to classify claims.
"""

from typing import List, Optional
from deepfact.evidence import extract, evaluate
from deepfact.models import (
    AlignmentVerdict,
    AtomicClaim,
    ClaimVerificationCell,
    CrossVerificationResult,
    ResearchPlan,
    SourceDocument,
)
from deepfact.scoring import ScoringEngine


class FactCheckerAgent:
    """Performs claim extraction, N x M cross-verification, and truth scoring."""

    def __init__(
        self,
        name: str = "FactCheckerAgent",
        scoring_engine: Optional[ScoringEngine] = None,
    ):
        self.name = name
        self.scoring_engine = scoring_engine or ScoringEngine()

    def verify(
        self,
        sources: List[SourceDocument],
        plan: ResearchPlan,
    ) -> CrossVerificationResult:
        """Execute full claim extraction and cross-verification pipeline.

        Args:
            sources: List of retrieved evidence source documents.
            plan: ResearchPlan containing research focus.

        Returns:
            CrossVerificationResult containing claims, sources, and scored cells.
        """
        source_map = {s.source_id: s for s in sources}

        if len(source_map) != len(sources) or any(
            not key.strip() or key.startswith(("CLM-", "SEC-")) for key in source_map
        ):
            raise ValueError("Source IDs must be unique, nonempty and outside CLM-/SEC- namespaces")

        # 1. Phase A: Candidate Claim Extraction
        candidate_claims = self._extract_claims(sources, plan)

        # 2. Phase B: Build N x M Cross-Verification Matrix
        all_cells: List[ClaimVerificationCell] = []
        verified_claims: List[AtomicClaim] = []

        for claim in candidate_claims:
            claim_cells: List[ClaimVerificationCell] = []

            for source in sources:
                cell = self._evaluate_source_alignment(claim, source)
                claim_cells.append(cell)
                all_cells.append(cell)

            # 3. Phase C: Compute Mathematical Truth Score
            score, status, metrics, supporting, contradicting = self.scoring_engine.score_claim(
                cells=claim_cells,
                source_map=source_map,
            )

            claim.confidence_score = score
            claim.status = status
            claim.supporting_sources = supporting
            claim.contradicting_sources = contradicting
            claim.evidence_cells = claim_cells
            claim.metrics = metrics

            verified_claims.append(claim)

        # Sort claims by confidence score descending
        verified_claims.sort(key=lambda c: c.confidence_score, reverse=True)

        return CrossVerificationResult(
            claims=verified_claims,
            sources=sources,
            matrix=all_cells,
        )

    def _extract_claims(self, sources, plan):
        return extract(sources)

    def _evaluate_source_alignment(self, claim, source):
        return evaluate(claim, source)
