"""Pre-packaged realistic multi-source knowledge corpus for DeepFact Researcher.

Provides 2 distinct, highly technical scenarios:
1. Frontier LLM Benchmarks & Compute Claims (frontier_llm)
2. Solid-State Battery Breakthrough Claims (solid_state_battery)
"""

from typing import Dict, List
from deepfact.models import SourceDocument


SCENARIOS: Dict[str, Dict] = {
    "frontier_llm": {
        "title": "Frontier LLM Benchmarks & Compute Claims",
        "default_query": "Did Nexus-100B achieve 85.2% on MMLU, train for under $500k, and avoid benchmark contamination?",
        "topic": "Nexus-100B Frontier LLM Performance, Compute Economics & Data Integrity Audit",
        "sub_questions": [
            "Did Nexus-100B genuinely achieve 85.2% accuracy on the standardized MMLU benchmark?",
            "Was the model pre-trained with total compute expenses under $500,000?",
            "Is the pre-training dataset completely free of test-set data contamination?",
        ],
        "sources": [
            SourceDocument(
                source_id="SRC-01",
                title="ArXiv:2405.1120 - Rigorous Empirical Evaluation of Nexus-100B Architecture",
                domain="arxiv.org (Academic Preprint / Peer Reviewed)",
                url_or_ref="https://arxiv.org/abs/2405.1120",
                credibility_weight=0.95,
                publish_date="2025-05-18",
                passages=[
                    "Under standardized 5-shot evaluation on the Massive Multitask Language Understanding (MMLU) benchmark without chain-of-thought prompt engineering, Nexus-100B achieves 85.2% accuracy.",
                    "An exhaustive audit of cluster telemetry provided by CloudCompute demonstrates 1,240,000 H100-hours consumed across pre-training phases. At current prevailing market amortized rates ($2.20-$2.50/hr), aggregate compute expenses totaled approximately $2.85M, directly refuting sub-$500k budget assertions.",
                    "Contamination analysis using 13-gram exact matches reveals a 3.4% overlap between pre-training documents and MMLU test questions, indicating non-trivial benchmark leakage.",
                    "Nexus-100B employs a 100-billion parameter dense transformer architecture with grouped-query attention and 32k context window.",
                ],
            ),
            SourceDocument(
                source_id="SRC-02",
                title="NexusAI Official Press Release - Announcing Nexus-100B Frontier Intelligence",
                domain="nexusai.company (Corporate Vendor PR)",
                url_or_ref="https://nexusai.company/news/2025-nexus-100b",
                credibility_weight=0.55,
                publish_date="2025-05-15",
                passages=[
                    "Nexus-100B achieves an astonishing 85.2% score on MMLU, setting a world record for open-weights 100B models.",
                    "Thanks to our revolutionary curriculum optimization and synthetic data pipeline, total pre-training compute was strictly constrained to $480,000.",
                    "Nexus-100B was trained on meticulously scrubbed datasets with zero data contamination across all standard benchmarks.",
                    "The model delivers state-of-the-art reasoning at one-sixth the inference cost of comparable proprietary frontier models.",
                ],
            ),
            SourceDocument(
                source_id="SRC-03",
                title="Stanford HELM Independent Reproducibility Audit: Nexus-100B",
                domain="crfm.stanford.edu (Academic Benchmark Consortium)",
                url_or_ref="https://crfm.stanford.edu/helm/audits/nexus-100b",
                credibility_weight=0.92,
                publish_date="2025-06-02",
                passages=[
                    "Our independent harness replication recorded an average accuracy of 85.1% across 57 MMLU subjects for Nexus-100B, fully validating the reported performance within statistical noise.",
                    "Theoretical FLOP calculations based on 100B parameters trained over 4.2 trillion tokens yield ~2.5 x 10^24 FLOPs. A $500k budget would require hardware efficiency exceeding 100% of theoretical peak FP8 throughput, which is physically impossible; true cost lies between $2.4M and $3.1M.",
                    "Re-evaluation on held-out decontaminated test splits resulted in a modest performance reduction to 82.7%, confirming that training set leakage inflated headline numbers.",
                ],
            ),
            SourceDocument(
                source_id="SRC-04",
                title="Semiconductor & AI Cluster Economics Quarterly Review",
                domain="semi-insights.io (Industry Technical Analysis)",
                url_or_ref="https://semi-insights.io/reports/ai-training-costs-q2-2025",
                credibility_weight=0.78,
                publish_date="2025-06-10",
                passages=[
                    "Cluster allocation telemetry confirms NexusAI contracted a 2,048 H100 cluster for 25 continuous days, implying minimum capital/rental expenditure of $2.6M.",
                    "Independent n-gram verification corroborates ArXiv and Stanford findings: token contamination between 3.0% and 3.5% was detected in the pre-training corpus.",
                    "Third-party reproduction confirmed the 85.2% MMLU raw score on open-source evaluation harnesses.",
                ],
            ),
        ],
    },
    "solid_state_battery": {
        "title": "Solid-State Battery Breakthrough Claims",
        "default_query": "Does VoltSolid-Gen3 achieve 550 Wh/kg, charge in 15 min with zero dendrites, and deliver commercial EVs by 2026?",
        "topic": "VoltSolid-Gen3 Solid-State Battery: Energy Density, Fast Charging & Commercialization Claims",
        "sub_questions": [
            "Does VoltSolid-Gen3 achieve 550 Wh/kg gravimetric energy density?",
            "Can the cell charge to 80% in 15 minutes without lithium dendrite formation?",
            "Is VoltSolid ready for high-volume commercial automotive deployment by Q4 2026?",
        ],
        "sources": [
            SourceDocument(
                source_id="SRC-01",
                title="Nature Materials Vol 32 - Operando Analysis of Silicon-Solid Electrolyte Interfaces",
                domain="nature.com (Peer-Reviewed Scientific Journal)",
                url_or_ref="https://doi.org/10.1038/s41563-025-01890-x",
                credibility_weight=0.98,
                publish_date="2025-04-12",
                passages=[
                    "Single-layer coin cell prototypes demonstrate a gravimetric energy density of 548 Wh/kg when discharged at 0.1C at 25°C.",
                    "Synchrotron X-ray tomography reveals that charging at 4C rates (15 min to 80%) initiates lithium dendritic penetration along grain boundaries within 150 cycles.",
                    "Interfacial mechanical degradation at pouch-cell scale necessitates continuous external stack pressure of >5 MPa, remaining an active barrier to automotive packaging.",
                ],
            ),
            SourceDocument(
                source_id="SRC-02",
                title="VoltSolid Energy Global Unveil Press Release",
                domain="voltsolidenergy.com (Corporate Vendor PR)",
                url_or_ref="https://voltsolidenergy.com/press/gen3-announcement",
                credibility_weight=0.48,
                publish_date="2025-04-05",
                passages=[
                    "VoltSolid-Gen3 delivers 550 Wh/kg, offering EV ranges in excess of 800 miles on a single charge.",
                    "Our proprietary ceramic-polymer electrolyte completely eliminates dendrite formation, enabling repeatable 15-minute ultra-fast charging to 80% capacity.",
                    "Commercial deliveries to Tier-1 automotive partners are slated to begin in Q4 2026 across Europe and North America.",
                ],
            ),
            SourceDocument(
                source_id="SRC-03",
                title="National Renewable Energy Laboratory (NREL) Technical Evaluation",
                domain="nrel.gov (National Laboratory / Government Audit)",
                url_or_ref="https://www.nrel.gov/docs/fy25osti/battery-solid-eval.pdf",
                credibility_weight=0.94,
                publish_date="2025-05-20",
                passages=[
                    "NREL calorimetric testing confirmed specific energy of 546 Wh/kg for coin cells under low-rate testing conditions.",
                    "Fast-charge cycling experiments showed rapid impedance growth and dendrite-induced micro-shorts beginning after 160 cycles under 4C charge rates.",
                    "Manufacturing scale-up assessment indicates factory pilot lines will not achieve automotive PPAP qualification before 2028-2029.",
                ],
            ),
            SourceDocument(
                source_id="SRC-04",
                title="Battery Tech Insights Monthly Supply Chain Intelligence",
                domain="batterytechinsights.org (Independent Industry Analysis)",
                url_or_ref="https://batterytechinsights.org/2025/solid-state-reality-check",
                credibility_weight=0.76,
                publish_date="2025-06-01",
                passages=[
                    "Sample evaluations replicate specific energy above 540 Wh/kg in controlled laboratory environments.",
                    "Automakers confirm VoltSolid agreements are non-binding technical exploration MoUs, not production supply contracts for 2026.",
                    "External stack pressure fixture requirements add significant pack-level mass, reducing effective pack-level density to ~380 Wh/kg.",
                ],
            ),
        ],
    },
}


def get_scenario(name: str = "frontier_llm") -> Dict:
    """Retrieve scenario payload by name."""
    clean_name = name.lower().strip()
    if clean_name in ("llm", "frontier_llm", "ai", "benchmark"):
        return SCENARIOS["frontier_llm"]
    elif clean_name in ("battery", "solid_state_battery", "ev"):
        return SCENARIOS["solid_state_battery"]
    elif clean_name in SCENARIOS:
        return SCENARIOS[clean_name]
    else:
        # Default fallback
        return SCENARIOS["frontier_llm"]
