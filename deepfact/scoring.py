"""Mathematical Truth Confidence Scoring Engine for DeepFact Researcher.

Implements the Weighted Evidence Consensus formulation:
- Computes effective supporting and contradicting evidence masses (M+, M-)
- Calculates Laplace-smoothed base confidence ratio (R_k)
- Factors in source diversity and corroboration multiplier (D_k)
- Penalizes conflicting assertions proportional to contradiction mass
- Classifies claims into VERIFIED, DISPUTED, or UNVERIFIED
"""

from urllib.parse import urlsplit
from typing import Dict, List, Tuple
from deepfact.models import (
    AlignmentVerdict,
    ClaimStatus,
    ClaimVerificationCell,
    ScoringMetrics,
    SourceDocument,
)


def _origins(sources):
    """Merge transitive links by publisher, reference or copied document."""
    parents = {}
    seen = {}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for sid, source in sources.items():
        parents[sid] = sid
        domain = source.domain.casefold().split(" (")[0].strip().removeprefix("www.")
        ref = source.url_or_ref.strip().split("#")[0].split("?")[0].rstrip("/")
        try:
            host = (urlsplit(ref).hostname or "").removeprefix("www.")
        except ValueError:
            host = ""
        body = " ".join(" ".join(source.passages).casefold().split())
        keys = [("host", domain or host or "unknown"), ("host", host),
                ("ref", ref), ("body", body)]
        for kind, value in keys:
            if value:
                other = seen.setdefault((kind, value), sid)
                parents[root(sid)] = root(other)
    return {sid: root(sid) for sid in sources}


class ScoringEngine:
    """Computes mathematical truth confidence scores for claims given source evaluations."""

    def __init__(
        self,
        laplace_epsilon: float = 0.05,
        verified_threshold: float = 0.75,
        min_supporting_sources: int = 2,
        unverified_threshold: float = 0.50,
        overwhelming_support_ratio: float = 4.0,
    ):
        """Initialize the scoring engine with configurable hyperparameters.

        Args:
            laplace_epsilon: Smoothing constant preventing division by zero and extreme shifts.
            verified_threshold: Minimum composite confidence score T_k for VERIFIED status.
            min_supporting_sources: Minimum independent supporting sources needed for VERIFIED.
            unverified_threshold: Threshold below which claims default to UNVERIFIED.
            overwhelming_support_ratio: M+ / M- ratio required to verify despite minor dissent.
        """
        self.epsilon = laplace_epsilon
        self.verified_threshold = verified_threshold
        self.min_supporting_sources = min_supporting_sources
        self.unverified_threshold = unverified_threshold
        self.overwhelming_support_ratio = overwhelming_support_ratio

    def score_claim(
        self,
        cells: List[ClaimVerificationCell],
        source_map: Dict[str, SourceDocument],
    ) -> Tuple[float, ClaimStatus, ScoringMetrics, List[str], List[str]]:
        """Score a single claim based on its verification cells and source metadata.

        Args:
            cells: List of ClaimVerificationCell for this claim across sources.
            source_map: Map of source_id to SourceDocument.

        Returns:
            Tuple of (confidence_score, status, scoring_metrics, supporting_ids, contradicting_ids).
        """
        supporting_sources: List[str] = []
        contradicting_sources: List[str] = []

        m_plus: float = 0.0
        m_minus: float = 0.0

        origins = _origins(source_map)
        best = {}
        for cell in cells:
            source = source_map.get(cell.source_id)
            if not source:
                continue

            cred = max(0.0, min(1.0, source.credibility_weight))
            rel = max(0.0, min(1.0, cell.relevance_score))
            effective_mass = cred * rel

            if effective_mass <= 0 or cell.verdict == AlignmentVerdict.NEUTRAL:
                continue
            key = (origins[cell.source_id], cell.verdict)
            best[key] = max(best.get(key, (0.0, "")), (effective_mass, cell.source_id))

        # Keep every original quote in the matrix/DAG, but count at most
        # one representative per direction and origin in the score.
        for (_, verdict), (mass, sid) in best.items():
            if verdict == AlignmentVerdict.SUPPORT:
                m_plus += mass
                supporting_sources.append(sid)
            elif verdict == AlignmentVerdict.CONTRADICT:
                m_minus += mass
                contradicting_sources.append(sid)

        # 1. Base confidence ratio with Laplace smoothing
        base_ratio = (m_plus + self.epsilon) / (m_plus + m_minus + (2.0 * self.epsilon))

        # 2. Source diversity factor: D_k = min(1.0, 0.5 + 0.25 * |S+|)
        # Note: if |S+| == 0, diversity is 0.5, but m_plus is 0
        num_supporting = len(supporting_sources)
        if num_supporting == 0:
            diversity_multiplier = 0.5
        else:
            diversity_multiplier = min(1.0, 0.5 + (0.25 * num_supporting))

        # 3. Contradiction penalty
        total_mass = m_plus + m_minus
        if m_minus > 0.0:
            contradiction_ratio = m_minus / total_mass if total_mass > 0.0 else 0.0
            contradiction_penalty = max(0.0, 1.0 - contradiction_ratio)
            confidence_score = base_ratio * diversity_multiplier * contradiction_penalty
        else:
            contradiction_penalty = 1.0
            confidence_score = min(1.0, base_ratio * diversity_multiplier)

        # Clamp score to [0.0, 1.0]
        confidence_score = max(0.0, min(1.0, round(confidence_score, 4)))

        # 4. Status determination
        has_contradiction = m_minus > 0.0 and len(contradicting_sources) > 0
        is_overwhelming = (
            has_contradiction
            and m_minus > 0.0
            and (m_plus / m_minus >= self.overwhelming_support_ratio)
        )

        if (
            confidence_score >= self.verified_threshold
            and num_supporting >= self.min_supporting_sources
            and (not has_contradiction or is_overwhelming)
        ):
            status = ClaimStatus.VERIFIED
        elif has_contradiction and num_supporting > 0 and not is_overwhelming:
            status = ClaimStatus.DISPUTED
        elif has_contradiction and num_supporting == 0:
            status = ClaimStatus.DISPUTED
        else:
            status = ClaimStatus.UNVERIFIED

        metrics = ScoringMetrics(
            supporting_mass=round(m_plus, 4),
            contradicting_mass=round(m_minus, 4),
            base_ratio=round(base_ratio, 4),
            diversity_multiplier=round(diversity_multiplier, 4),
            contradiction_penalty=round(contradiction_penalty, 4),
            confidence_score=confidence_score,
        )

        return confidence_score, status, metrics, supporting_sources, contradicting_sources
