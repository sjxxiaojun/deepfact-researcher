"""DeepFact Researcher: Multi-Agent Research & Fact-Verification System."""

from deepfact.models import (
    AlignmentVerdict,
    ClaimStatus,
    AtomicClaim,
    ClaimVerificationCell,
    SourceDocument,
    ResearchPlan,
    CitationDAG,
    CrossVerificationResult,
    ResearchReport,
)
from deepfact.pipeline import DeepFactPipeline

__version__ = "1.0.0"
__all__ = [
    "AlignmentVerdict",
    "ClaimStatus",
    "AtomicClaim",
    "ClaimVerificationCell",
    "SourceDocument",
    "ResearchPlan",
    "CitationDAG",
    "CrossVerificationResult",
    "ResearchReport",
    "DeepFactPipeline",
]
