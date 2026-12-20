"""Scripted decisions for the bundled mock corpus only."""

from typing import List
from deepfact.agents.fact_checker import FactCheckerAgent
from deepfact.models import (
    AlignmentVerdict, AtomicClaim, ClaimVerificationCell, SourceDocument,
)


class DemoFactChecker(FactCheckerAgent):
    def __init__(self, scoring_engine, battery):
        super().__init__(scoring_engine=scoring_engine)
        self.battery = battery

    def _extract_claims(self, sources, plan):
        if not self.battery:
            return [
                AtomicClaim(
                    claim_id="CLM-01",
                    statement="Nexus-100B achieves 85.2% accuracy on the standardized 5-shot MMLU benchmark.",
                    category="Benchmark Performance",
                ),
                AtomicClaim(
                    claim_id="CLM-02",
                    statement="Nexus-100B pre-training compute cost was strictly constrained to under $500,000.",
                    category="Compute Economics",
                ),
                AtomicClaim(
                    claim_id="CLM-03",
                    statement="Nexus-100B training corpus contains zero data contamination on benchmark test sets.",
                    category="Data Integrity",
                ),
                AtomicClaim(
                    claim_id="CLM-04",
                    statement="Nexus-100B employs a 100-billion parameter dense transformer architecture.",
                    category="Model Architecture",
                ),
            ]

        else:
            return [
                AtomicClaim(
                    claim_id="CLM-01",
                    statement="VoltSolid-Gen3 achieves 548-550 Wh/kg gravimetric energy density in prototype cells.",
                    category="Energy Density",
                ),
                AtomicClaim(
                    claim_id="CLM-02",
                    statement="VoltSolid-Gen3 operates with zero lithium dendrite formation during 15-minute fast charging.",
                    category="Fast Charging & Safety",
                ),
                AtomicClaim(
                    claim_id="CLM-03",
                    statement="VoltSolid-Gen3 is ready for commercial automotive production and OEM delivery by Q4 2026.",
                    category="Commercial Readiness",
                ),
                AtomicClaim(
                    claim_id="CLM-04",
                    statement="VoltSolid pouch-cell operation requires continuous external mechanical stack pressure exceeding 5 MPa.",
                    category="Mechanical Packaging",
                ),
            ]

    def _evaluate_source_alignment(self, claim, source):
        align = self._align_battery_claim if self.battery else self._align_llm_claim
        return align(claim.claim_id, source.source_id, source)

    def _align_llm_claim(
        self,
        claim_id: str,
        source_id: str,
        source: SourceDocument,
    ) -> ClaimVerificationCell:
        """Precise alignment for LLM benchmark scenario."""
        if claim_id == "CLM-01":  # 85.2% MMLU
            if source_id in ("SRC-01", "SRC-02", "SRC-03", "SRC-04"):
                quote = self._find_matching_passage(source, ["85.2%", "85.1%", "mmlu"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.SUPPORT,
                    evidence_quote=quote,
                    relevance_score=0.96 if source_id in ("SRC-01", "SRC-03") else 0.90,
                )

        elif claim_id == "CLM-02":  # Under $500k compute
            if source_id == "SRC-02":
                quote = self._find_matching_passage(source, ["$480,000", "constrained", "$500,000"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.SUPPORT,
                    evidence_quote=quote,
                    relevance_score=0.95,
                )
            elif source_id in ("SRC-01", "SRC-03", "SRC-04"):
                quote = self._find_matching_passage(source, ["$2.85M", "physically impossible", "$2.6M", "refuting"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.CONTRADICT,
                    evidence_quote=quote,
                    relevance_score=0.98 if source_id in ("SRC-01", "SRC-03") else 0.92,
                )

        elif claim_id == "CLM-03":  # Zero data contamination
            if source_id == "SRC-02":
                quote = self._find_matching_passage(source, ["zero data contamination", "scrubbed"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.SUPPORT,
                    evidence_quote=quote,
                    relevance_score=0.92,
                )
            elif source_id in ("SRC-01", "SRC-03", "SRC-04"):
                quote = self._find_matching_passage(source, ["contamination", "overlap", "leakage"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.CONTRADICT,
                    evidence_quote=quote,
                    relevance_score=0.95 if source_id in ("SRC-01", "SRC-03") else 0.90,
                )

        elif claim_id == "CLM-04":  # 100B dense architecture
            if source_id in ("SRC-01", "SRC-03"):
                quote = self._find_matching_passage(source, ["100-billion parameter", "100B parameters"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.SUPPORT,
                    evidence_quote=quote,
                    relevance_score=0.92,
                )

        return ClaimVerificationCell(
            claim_id=claim_id,
            source_id=source_id,
            verdict=AlignmentVerdict.NEUTRAL,
            evidence_quote="No direct corroboration or refutation in document.",
            relevance_score=0.0,
        )

    def _align_battery_claim(
        self,
        claim_id: str,
        source_id: str,
        source: SourceDocument,
    ) -> ClaimVerificationCell:
        """Precise alignment for Solid-State Battery scenario."""
        if claim_id == "CLM-01":  # 548-550 Wh/kg
            quote = self._find_matching_passage(source, ["548 Wh/kg", "550 Wh/kg", "546 Wh/kg", "540 Wh/kg"])
            if quote:
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.SUPPORT,
                    evidence_quote=quote,
                    relevance_score=0.95 if source_id in ("SRC-01", "SRC-03") else 0.88,
                )

        elif claim_id == "CLM-02":  # Zero dendrites in 15-min fast charging
            if source_id == "SRC-02":
                quote = self._find_matching_passage(source, ["eliminates dendrite", "15-minute"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.SUPPORT,
                    evidence_quote=quote,
                    relevance_score=0.95,
                )
            elif source_id in ("SRC-01", "SRC-03", "SRC-04"):
                quote = self._find_matching_passage(source, ["dendrite", "dendritic", "short"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.CONTRADICT,
                    evidence_quote=quote,
                    relevance_score=0.96 if source_id in ("SRC-01", "SRC-03") else 0.86,
                )

        elif claim_id == "CLM-03":  # Automotive delivery by Q4 2026
            if source_id == "SRC-02":
                quote = self._find_matching_passage(source, ["Q4 2026", "slated"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.SUPPORT,
                    evidence_quote=quote,
                    relevance_score=0.95,
                )
            elif source_id in ("SRC-03", "SRC-04"):
                quote = self._find_matching_passage(source, ["2028-2029", "not production supply contracts", "PPAP"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.CONTRADICT,
                    evidence_quote=quote,
                    relevance_score=0.94 if source_id == "SRC-03" else 0.88,
                )

        elif claim_id == "CLM-04":  # Stack pressure > 5 MPa
            if source_id in ("SRC-01", "SRC-04"):
                quote = self._find_matching_passage(source, ["5 MPa", "stack pressure"])
                return ClaimVerificationCell(
                    claim_id=claim_id,
                    source_id=source_id,
                    verdict=AlignmentVerdict.SUPPORT,
                    evidence_quote=quote,
                    relevance_score=0.94 if source_id == "SRC-01" else 0.82,
                )

        return ClaimVerificationCell(
            claim_id=claim_id,
            source_id=source_id,
            verdict=AlignmentVerdict.NEUTRAL,
            evidence_quote="No direct alignment statements found in source.",
            relevance_score=0.0,
        )

    def _find_matching_passage(self, source: SourceDocument, keywords: List[str]) -> str:
        """Find the passage with the highest occurrence of target keywords."""
        for p in source.passages:
            p_lower = p.lower()
            if any(k.lower() in p_lower for k in keywords):
                return p
        return source.passages[0] if source.passages else ""
