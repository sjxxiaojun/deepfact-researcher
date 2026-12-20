"""Comprehensive Test Suite for DeepFact Researcher.

Covers:
- Pydantic models serialization and validation
- Mathematical Truth Scoring engine (consensus, contradiction penalty, single-source penalty, edge cases)
- PlannerAgent query decomposition and entity extraction
- SearcherAgent retrieval and credibility ranking
- FactCheckerAgent N x M cross-verification matrix construction
- SynthesizerAgent report generation and Citation DAG topology
- End-to-end multi-agent pipeline on multiple scenarios and custom data
"""

import json
import tempfile
import pytest
from deepfact.models import (
    AlignmentVerdict,
    AtomicClaim,
    CitationDAG,
    ClaimStatus,
    ClaimVerificationCell,
    DAGEdge,
    DAGNode,
    ResearchPlan,
    SourceDocument,
)
from deepfact.scoring import ScoringEngine
from deepfact.agents.planner import PlannerAgent
from deepfact.agents.searcher import SearcherAgent
from deepfact.agents.fact_checker import FactCheckerAgent
from deepfact.agents.synthesizer import SynthesizerAgent
from deepfact.pipeline import DeepFactPipeline
from deepfact.graph import CitationDAGBuilder
from run_demo import load_sources


# ---------------------------------------------------------------------------
# 1. Pydantic Models & Serialization Tests
# ---------------------------------------------------------------------------

def test_models_serialization_roundtrip():
    source = SourceDocument(
        source_id="SRC-TEST-01",
        title="Test Journal Paper",
        domain="nature.com",
        url_or_ref="https://nature.com/articles/s41586",
        credibility_weight=0.95,
        publish_date="2025-01-01",
        passages=["Passage A: Test assertion confirms 99% accuracy."],
    )
    raw_dict = source.model_dump()
    recovered = SourceDocument.model_validate(raw_dict)
    assert recovered.source_id == "SRC-TEST-01"
    assert recovered.credibility_weight == 0.95
    assert len(recovered.passages) == 1

    claim = AtomicClaim(
        claim_id="CLM-TEST-01",
        statement="Model achieves 99% accuracy.",
        category="Performance",
        confidence_score=0.92,
        status=ClaimStatus.VERIFIED,
    )
    assert claim.claim_id == "CLM-TEST-01"
    assert claim.status == ClaimStatus.VERIFIED


def test_citation_dag_json_and_mermaid():
    nodes = [
        DAGNode(id="S1", type="source", label="Source 1", metadata={"credibility": 0.9}),
        DAGNode(id="C1", type="claim", label="Claim 1", metadata={"confidence": 0.85, "status": "VERIFIED"}),
        DAGNode(id="SEC1", type="synthesis_section", label="Section 1"),
    ]
    edges = [
        DAGEdge(source="S1", target="C1", relation="SUPPORT", weight=0.9),
        DAGEdge(source="C1", target="SEC1", relation="CITED_IN", weight=1.0),
    ]
    dag = CitationDAG(nodes=nodes, edges=edges)

    # JSON export test
    json_str = dag.to_json()
    parsed = json.loads(json_str)
    assert len(parsed["nodes"]) == 3
    assert len(parsed["edges"]) == 2

    # Mermaid export test
    mmd_str = dag.to_mermaid()
    assert "graph LR" in mmd_str
    assert "subgraph Sources" in mmd_str
    assert "subgraph Claims" in mmd_str
    assert "subgraph Report" in mmd_str
    assert "classDef verified" in mmd_str
    assert "S1 -->|Support (0.90)| C1" in mmd_str
    assert "C1 ==> SEC1" in mmd_str


# ---------------------------------------------------------------------------
# 2. Scoring Engine Mathematics Tests
# ---------------------------------------------------------------------------

def test_scoring_verified_consensus():
    """Two high-credibility sources supporting with no contradictions must yield VERIFIED."""
    engine = ScoringEngine()
    source1 = SourceDocument(
        source_id="S1", title="Paper 1", domain="arxiv.org", url_or_ref="url1",
        credibility_weight=0.95, publish_date="2025-01-01", passages=[],
    )
    source2 = SourceDocument(
        source_id="S2", title="Paper 2", domain="stanford.edu", url_or_ref="url2",
        credibility_weight=0.92, publish_date="2025-01-02", passages=[],
    )
    cells = [
        ClaimVerificationCell(claim_id="C1", source_id="S1", verdict=AlignmentVerdict.SUPPORT, relevance_score=1.0),
        ClaimVerificationCell(claim_id="C1", source_id="S2", verdict=AlignmentVerdict.SUPPORT, relevance_score=1.0),
    ]
    score, status, metrics, supporting, contradicting = engine.score_claim(
        cells=cells, source_map={"S1": source1, "S2": source2}
    )

    assert status == ClaimStatus.VERIFIED
    assert score >= 0.75
    assert len(supporting) == 2
    assert len(contradicting) == 0
    assert metrics.supporting_mass == pytest.approx(1.87, abs=0.01)
    assert metrics.contradicting_mass == 0.0
    assert metrics.diversity_multiplier == 1.0


def test_scoring_disputed_conflict():
    """Conflict between low-credibility PR and high-credibility audit must yield DISPUTED."""
    engine = ScoringEngine()
    pr_source = SourceDocument(
        source_id="S_PR", title="Vendor PR", domain="vendor.com", url_or_ref="url_pr",
        credibility_weight=0.55, publish_date="2025-01-01", passages=[],
    )
    audit_source = SourceDocument(
        source_id="S_AUDIT", title="Independent Audit", domain="audit.org", url_or_ref="url_audit",
        credibility_weight=0.95, publish_date="2025-01-02", passages=[],
    )
    cells = [
        ClaimVerificationCell(claim_id="C2", source_id="S_PR", verdict=AlignmentVerdict.SUPPORT, relevance_score=0.9),
        ClaimVerificationCell(claim_id="C2", source_id="S_AUDIT", verdict=AlignmentVerdict.CONTRADICT, relevance_score=0.95),
    ]
    score, status, metrics, supporting, contradicting = engine.score_claim(
        cells=cells, source_map={"S_PR": pr_source, "S_AUDIT": audit_source}
    )

    assert status == ClaimStatus.DISPUTED
    assert score < 0.40
    assert "S_PR" in supporting
    assert "S_AUDIT" in contradicting
    assert metrics.contradicting_mass > metrics.supporting_mass
    assert metrics.contradiction_penalty < 1.0


def test_scoring_unverified_single_source():
    """A claim supported by only 1 source (even with decent credibility) cannot be VERIFIED."""
    engine = ScoringEngine()
    source = SourceDocument(
        source_id="S1", title="Blog", domain="techblog.com", url_or_ref="url1",
        credibility_weight=0.70, publish_date="2025-01-01", passages=[],
    )
    cells = [
        ClaimVerificationCell(claim_id="C3", source_id="S1", verdict=AlignmentVerdict.SUPPORT, relevance_score=0.8),
    ]
    score, status, metrics, supporting, contradicting = engine.score_claim(
        cells=cells, source_map={"S1": source}
    )

    assert status == ClaimStatus.UNVERIFIED
    assert len(supporting) == 1
    # Diversity multiplier for 1 source is 0.75
    assert metrics.diversity_multiplier == 0.75


def test_scoring_overwhelming_consensus():
    """4 high-credibility sources supporting vs 1 low-credibility dissent (ratio >= 4.0)."""
    engine = ScoringEngine(overwhelming_support_ratio=4.0)
    sources = {
        f"S{i}": SourceDocument(
            source_id=f"S{i}", title=f"Source {i}", domain=f"lab{i}.org", url_or_ref=f"url{i}",
            credibility_weight=0.9, publish_date="2025-01-01", passages=[],
        )
        for i in range(1, 5)
    }
    sources["S_DISSENT"] = SourceDocument(
        source_id="S_DISSENT", title="Fringe Blog", domain="fringe.net", url_or_ref="url_f",
        credibility_weight=0.15, publish_date="2025-01-01", passages=[],
    )

    cells = [
        ClaimVerificationCell(claim_id="C_OVW", source_id=f"S{i}", verdict=AlignmentVerdict.SUPPORT, relevance_score=1.0)
        for i in range(1, 5)
    ]
    cells.append(
        ClaimVerificationCell(claim_id="C_OVW", source_id="S_DISSENT", verdict=AlignmentVerdict.CONTRADICT, relevance_score=0.8)
    )

    score, status, metrics, supporting, contradicting = engine.score_claim(
        cells=cells, source_map=sources
    )

    assert status == ClaimStatus.VERIFIED
    assert metrics.supporting_mass / metrics.contradicting_mass >= 4.0
    assert score >= 0.75


def test_scoring_edge_case_empty_or_neutral():
    """No supporting and no contradicting cells returns UNVERIFIED with stable smoothed score."""
    engine = ScoringEngine()
    score, status, metrics, supporting, contradicting = engine.score_claim(
        cells=[], source_map={}
    )
    assert status == ClaimStatus.UNVERIFIED
    assert metrics.supporting_mass == 0.0
    assert metrics.contradicting_mass == 0.0
    # Laplace smoothing ensures base_ratio == 0.5
    assert metrics.base_ratio == 0.5
    assert score == 0.25  # 0.5 * 0.5


# ---------------------------------------------------------------------------
# 3. Agent Unit Tests
# ---------------------------------------------------------------------------

def test_planner_agent_decomposition():
    planner = PlannerAgent()
    plan = planner.plan(
        query="Did Nexus-100B achieve 85.2% on MMLU, train for under $500k, and avoid benchmark contamination?",
        scenario_hint="frontier_llm",
    )
    assert len(plan.sub_questions) >= 3
    assert len(plan.search_queries) >= 3
    assert len(plan.target_entities) >= 1
    assert any("Nexus-100B" in e for e in plan.target_entities)


def test_searcher_agent_retrieval():
    searcher = SearcherAgent(corpus_scenario="frontier_llm")
    plan = ResearchPlan(
        topic="Nexus-100B Audit",
        sub_questions=["Did Nexus-100B achieve 85.2% MMLU?"],
        search_queries=["Nexus-100B MMLU evaluation"],
        target_entities=["Nexus-100B"],
    )
    sources = searcher.search(plan)
    assert len(sources) == 4
    # Ensure sorted by credibility descending
    for i in range(len(sources) - 1):
        assert sources[i].credibility_weight >= sources[i + 1].credibility_weight


def test_demo_fact_checker_matrix_construction():
    from deepfact.demo_checker import DemoFactChecker
    checker = DemoFactChecker(ScoringEngine(), battery=False)
    sources = [
        SourceDocument(
            source_id="SRC-01", title="ArXiv Evaluation", domain="arxiv.org", url_or_ref="ref1",
            credibility_weight=0.95, publish_date="2025-05-18",
            passages=[
                "Under standardized 5-shot evaluation on the Massive Multitask Language Understanding (MMLU) benchmark without chain-of-thought prompt engineering, Nexus-100B achieves 85.2% accuracy.",
                "An exhaustive audit of cluster telemetry demonstrates 1,240,000 H100-hours consumed across pre-training phases. At current prevailing market amortized rates ($2.20-$2.50/hr), aggregate compute expenses totaled approximately $2.85M, directly refuting sub-$500k budget assertions.",
            ],
        ),
        SourceDocument(
            source_id="SRC-02", title="Vendor PR", domain="nexusai.company", url_or_ref="ref2",
            credibility_weight=0.55, publish_date="2025-05-15",
            passages=[
                "Nexus-100B achieves an astonishing 85.2% score on MMLU, setting a world record for open-weights 100B models.",
                "Thanks to our revolutionary curriculum optimization and synthetic data pipeline, total pre-training compute was strictly constrained to $480,000.",
            ],
        ),
    ]
    plan = ResearchPlan(
        topic="Nexus-100B Frontier LLM Performance",
        sub_questions=["Did Nexus-100B achieve 85.2% MMLU?", "Was compute under $500k?"],
        search_queries=["Nexus-100B MMLU", "Nexus-100B compute"],
        target_entities=["Nexus-100B"],
    )
    result = checker.verify(sources=sources, plan=plan)

    assert len(result.claims) >= 2
    # Matrix cell count should equal claims * sources
    assert len(result.matrix) == len(result.claims) * len(sources)

    # Check cell for CLM-01 and SRC-01
    c1_s1 = result.get_cell("CLM-01", "SRC-01")
    assert c1_s1 is not None
    assert c1_s1.verdict == AlignmentVerdict.SUPPORT

    # Check cell for CLM-02 and SRC-01
    c2_s1 = result.get_cell("CLM-02", "SRC-01")
    assert c2_s1 is not None
    assert c2_s1.verdict == AlignmentVerdict.CONTRADICT


def test_synthesizer_agent_report_and_dag():
    synthesizer = SynthesizerAgent()
    sources = [
        SourceDocument(
            source_id="S1", title="ArXiv Paper", domain="arxiv.org", url_or_ref="ref1",
            credibility_weight=0.95, publish_date="2025-01-01", passages=["Passage 1"],
        ),
    ]
    claims = [
        AtomicClaim(
            claim_id="CLM-01",
            statement="Model achieves 85.2% MMLU accuracy.",
            category="Performance",
            confidence_score=0.95,
            status=ClaimStatus.VERIFIED,
            supporting_sources=["S1"],
            contradicting_sources=[],
            evidence_cells=[
                ClaimVerificationCell(
                    claim_id="CLM-01", source_id="S1", verdict=AlignmentVerdict.SUPPORT,
                    evidence_quote="Passage 1", relevance_score=0.95
                )
            ],
        )
    ]
    plan = ResearchPlan(
        topic="Model Performance",
        sub_questions=["What is the MMLU score?"],
        search_queries=["MMLU"],
        target_entities=["Model"],
    )
    from deepfact.models import CrossVerificationResult
    matrix_res = CrossVerificationResult(claims=claims, sources=sources, matrix=claims[0].evidence_cells)

    report = synthesizer.synthesize(plan, sources, claims, matrix_res)
    assert "DeepFact Research Dossier" in report.title
    assert "Truth Verification Scorecard" in report.markdown
    assert "Executive Summary" in report.markdown
    assert len(report.dag.nodes) >= 2
    assert len(report.dag.edges) >= 1


# ---------------------------------------------------------------------------
# 4. End-to-End Pipeline Integration Tests
# ---------------------------------------------------------------------------

def test_pipeline_frontier_llm_scenario():
    """Test full pipeline execution on Frontier LLM scenario."""
    pipeline = DeepFactPipeline(scenario_hint="frontier_llm")
    report = pipeline.run()

    assert report.topic is not None
    assert len(report.verification_result.sources) == 4
    assert len(report.verification_result.claims) == 4

    verified_claims = [c for c in report.verification_result.claims if c.status == ClaimStatus.VERIFIED]
    disputed_claims = [c for c in report.verification_result.claims if c.status == ClaimStatus.DISPUTED]

    # Benchmark score & 100B architecture should be verified
    assert len(verified_claims) >= 2
    # Compute <$500k & zero contamination should be disputed
    assert len(disputed_claims) >= 2

    # Verify DAG validity
    dag = report.dag
    node_ids = {n.id for n in dag.nodes}
    assert "SRC-01" in node_ids
    assert "CLM-01" in node_ids
    assert len(dag.edges) > 0


def test_pipeline_battery_scenario():
    """Test full pipeline execution on Solid-State Battery scenario."""
    pipeline = DeepFactPipeline(scenario_hint="solid_state_battery")
    report = pipeline.run()

    assert len(report.verification_result.sources) == 4
    assert len(report.verification_result.claims) == 4

    verified_claims = [c for c in report.verification_result.claims if c.status == ClaimStatus.VERIFIED]
    disputed_claims = [c for c in report.verification_result.claims if c.status == ClaimStatus.DISPUTED]

    assert len(verified_claims) >= 2
    assert len(disputed_claims) >= 2


def test_pipeline_custom_corpus_injection():
    """Test pipeline with externally provided custom documents."""
    custom_sources = [
        SourceDocument(
            source_id="CUSTOM-01",
            title="Custom Research Lab Trial",
            domain="customlab.io",
            url_or_ref="https://customlab.io/report",
            credibility_weight=0.90,
            publish_date="2025-07-01",
            passages=[
                "The custom agent achieved 92.4% success rate across 500 autonomous tasks.",
                "Total energy consumption was measured at 14.2 kWh.",
            ],
        ),
        SourceDocument(
            source_id="CUSTOM-02",
            title="Independent Verification Agency",
            domain="audit-standard.org",
            url_or_ref="https://audit-standard.org/check",
            credibility_weight=0.92,
            publish_date="2025-07-05",
            passages=[
                "We confirm the 92.4% success rate under isolated sandbox conditions.",
            ],
        ),
    ]
    pipeline = DeepFactPipeline(
        scenario_hint="frontier_llm",
        custom_sources=custom_sources,
    )
    plan = ResearchPlan(
        topic="Custom Agent Evaluation",
        sub_questions=["What is the task success rate?"],
        search_queries=["success rate"],
        target_entities=["Custom Agent"],
    )
    report = pipeline.run(query="What is the task success rate of Custom Agent?")
    assert len(report.verification_result.sources) == 2
    assert len(report.verification_result.claims) > 0
    assert report.dag is not None


def test_load_sources_validates_enterprise_evidence_file():
    payload = [{
        "source_id": "S1",
        "title": "Audit",
        "domain": "audit.example",
        "url_or_ref": "https://audit.example/report",
        "publish_date": "2026-01-01",
        "passages": ["The measured value is 42."],
    }]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.flush()
        sources = load_sources(handle.name)
    assert sources[0].source_id == "S1"
