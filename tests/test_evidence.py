"""Synthetic model measurements only. No network or model calls."""

from graphlib import TopologicalSorter

import pytest

from deepfact.agents.fact_checker import FactCheckerAgent
from deepfact.models import AlignmentVerdict as V, AtomicClaim, ClaimStatus, SourceDocument
from deepfact.pipeline import DeepFactPipeline


def doc(sid, *passages, domain=None, ref=None, weight=0.95):
    return SourceDocument(
        source_id=sid, title="Test", domain=domain or f"{sid}.test",
        url_or_ref=ref or f"https://{sid}.test/report", credibility_weight=weight,
        publish_date="2026-12-18", passages=list(passages),
    )


def run(*sources):
    return DeepFactPipeline(custom_sources=list(sources)).run(query="MMLU compute H100 battery")


SCORE = "Nova-X scored 85.2% on MMLU."


@pytest.mark.parametrize("claim,evidence,expected", [
    (SCORE, "Nova-X achieved 85.20 percent on MMLU.", V.SUPPORT),
    (SCORE, "Nova-X scored 85.21% on MMLU.", V.CONTRADICT),
    (SCORE, "Nova-X did not score 85.2% on MMLU.", V.CONTRADICT),
    (SCORE, "Nova-X didn't score 81% on MMLU.", V.NEUTRAL),
    (SCORE, "Nova-Y scored 85.2% on MMLU.", V.NEUTRAL),
    (SCORE, "Nova-X scored 85.2% on MMLU-Pro.", V.NEUTRAL),
    (SCORE, "Nova-X scored 85.2 on MMLU.", V.NEUTRAL),
    (SCORE, "Nova-X scored about 85.2% on MMLU.", V.NEUTRAL),
    (SCORE, "Nova-X scored 85.2% on MMLU?", V.NEUTRAL),
    ("Nova latency 250 ms", "Nova latency 0.25 s", V.SUPPORT),
    ("Nova latency 250 ms", "Nova latency 250 s", V.CONTRADICT),
    ("Nova speed 50 tokens/s", "Nova speed 50 ms", V.NEUTRAL),
    ("Nova compute $480,000", "Nova compute $0.48M", V.SUPPORT),
    ("Nova compute $480,000", "Nova compute $500k", V.CONTRADICT),
    ("Nova supports tools", "Nova does not support tools", V.CONTRADICT),
    ("Nova 未达到 90%。", "Nova 达到 90%。", V.CONTRADICT),
    ("Nova no contamination", "Nova no contamination", V.SUPPORT),
    ("Nova 5-shot MMLU 88%", "Nova 0-shot MMLU 88%", V.NEUTRAL),
    ("Nova 5-shot MMLU 88%", "Nova 5-shot MMLU 89%", V.CONTRADICT),
    ("Nova latency 50 ms at 20 tokens/s", "Nova latency 20 ms at 50 tokens/s", V.NEUTRAL),
])
def test_alignment(claim, evidence, expected):
    c = AtomicClaim(claim_id="CLM-01", statement=claim)
    cell = FactCheckerAgent()._evaluate_source_alignment(c, doc("SRC-01", evidence))
    assert cell.verdict == expected
    assert cell.evidence_quote == ("" if expected == V.NEUTRAL else evidence)


def test_real_matrix_dag_and_decimals():
    other = "Nova-X scored 78.4% on MMLU."
    report = run(doc("SRC-02", "Intro. " + SCORE), doc("SRC-01", other))
    result = report.verification_result
    assert {c.statement for c in result.claims} == {SCORE, other}
    assert len(result.matrix) == 4
    assert all(c.status == ClaimStatus.DISPUTED for c in result.claims)
    assert result.get_cell("CLM-01", "SRC-01").evidence_quote == other
    assert "Nexus" not in report.markdown
    ids = {node.id for node in report.dag.nodes}
    assert all(e.source in ids and e.target in ids for e in report.dag.edges)
    assert {"SUPPORT", "CONTRADICT", "CITED_IN"} <= {e.relation for e in report.dag.edges}


@pytest.mark.parametrize("kind", ["domain", "ref", "copy", "zero", "independent"])
def test_origin_mass(kind):
    a = doc("a", SCORE)
    b = doc("b", SCORE if kind == "copy" else SCORE.replace("85.2", "85.20"),
            domain="WWW.A.TEST" if kind == "domain" else None,
            ref="https://a.test/report?utm_campaign=x" if kind == "ref" else None,
            weight=0 if kind == "zero" else 0.95)
    result = run(a, b).verification_result
    assert len(result.claims) == 1
    claim = result.claims[0]
    assert len(claim.evidence_cells) == 2
    independent = kind == "independent"
    assert claim.metrics.supporting_mass == (1.9 if independent else 0.95)
    assert claim.status == (ClaimStatus.VERIFIED if independent else ClaimStatus.UNVERIFIED)


def test_no_fallback_or_id_collision():
    assert run().verification_result.sources == []
    assert run(doc("a", "Nothing measurable here.")).verification_result.claims == []
    with pytest.raises(ValueError):
        run(doc("x", SCORE), doc("x", SCORE))


def test_mixed_source_abstains():
    result = run(doc("a", SCORE, SCORE.replace("85.2", "75.2"))).verification_result
    assert len(result.matrix) == 2
    assert all(cell.verdict == V.NEUTRAL for cell in result.matrix)


def test_versions_are_not_results():
    result = run(doc("one", "Nova 4.1 supports tools."),
                 doc("two", "Nova 4.2 supports tools.")).verification_result
    assert len(result.claims) == 2
    assert all(not c.contradicting_sources for c in result.claims)


def test_copied_dissent_does_not_inflate_mass():
    other = SCORE.replace("85.2", "75.2")
    result = run(doc("a", SCORE), doc("b", other), doc("c", other)).verification_result
    claim = next(c for c in result.claims if c.statement == SCORE)
    assert claim.metrics.contradicting_mass == 0.95
    assert len(claim.contradicting_sources) == 1


def test_builtin_names_do_not_activate_demo():
    text = "Nexus-100B scored 42.1% on MMLU."
    report = DeepFactPipeline(custom_sources=[doc("SRC-01", text)]).run(
        query="Nexus-100B compute", scenario_override="battery")
    assert [c.statement for c in report.verification_result.claims] == [text]
    assert "85.2%" not in report.markdown


@pytest.mark.parametrize("left,right", [
    ("Nova is available.", "Nova was available."),
    ("Nova has 20 GB.", "Nova had 20 GB."),
    ("Nova has scored 85% on MMLU.", "Nova had scored 85% on MMLU."),
    ("Nova scores 85% on MMLU.", "Nova scored 85% on MMLU."),
    ("Nova latency is 250 ms.", "Nova latency was 300 ms."),
    ("Nova supports tools.", "Nova did not support tools."),
    ("Nova was available.", "Nova is not available."),
    ("Nova supports tools in 2024.", "Nova supports tools in 2025."),
    ("Nova supports tools since 2024.", "Nova supports tools since 2025."),
    ("Nova supports tools for 5 years.", "Nova supports tools for 6 years."),
    ("Nova supports tools as of March 1, 2025.", "Nova supports tools as of March 2, 2025."),
    ("Nova supports tools on 2025/01/01.", "Nova supports tools on 2025/02/01."),
    ("Nova supports tools before 2025.", "Nova supports tools after 2025."),
    ("Nova supports tools from 2024 to 2025.", "Nova supports tools from 2025 to 2026."),
    ("Nova 2024年支持工具。", "Nova 2025年支持工具。"),
    ("Nova supports tools on day 1.", "Nova supports tools on day 2."),
    ("Nova scores 85% in 2024.", "Nova scores 85% in 2025."),
    ("Nova is available.", "Nova has been available."),
    ("Nova supported tools.", "Nova supports tools."),
    ("Nova supports tools.", "Nova failed to support tools."),
    ("Nova had 20 GB.", "Nova does not have 20 GB."),
    ("Nova supports tools in March 2024.", "Nova supports tools in March 2025."),
    ("Nova supports tools in Q1 2024.", "Nova supports tools in Q1 2025."),
    ("Nova is available at 12:00.", "Nova is available at 13:00."),
    ("Nova is available after 5 seconds.", "Nova is available after 6 seconds."),
    ("Nova 4.1 supported tools.", "Nova 4.2 supported tools."),
    ("Nova 4.1 had 20 GB.", "Nova 4.2 had 20 GB."),
    ("Nova can support tools.", "Nova supports tools."),
    ("Nova models are available.", "Nova models were available."),
])
def test_temporal_scope_pipeline(left, right):
    report = run(doc("a", left), doc("b", right))
    result = report.verification_result
    assert {c.statement for c in result.claims} == {left, right}
    assert len(result.matrix) == 4
    for claim in result.claims:
        own, other = ("a", "b") if claim.statement == left else ("b", "a")
        assert claim.status == ClaimStatus.UNVERIFIED
        assert claim.metrics.supporting_mass == 0.95
        assert claim.metrics.contradicting_mass == 0
        assert result.get_cell(claim.claim_id, own).verdict == V.SUPPORT
        assert result.get_cell(claim.claim_id, own).evidence_quote == claim.statement
        assert result.get_cell(claim.claim_id, other).verdict == V.NEUTRAL
        assert result.get_cell(claim.claim_id, other).evidence_quote == ""
        assert not any(e.source == other and e.target == claim.claim_id for e in report.dag.edges)
    ids = {node.id for node in report.dag.nodes}
    assert len(ids) == len(report.dag.nodes)
    assert all(e.source in ids and e.target in ids for e in report.dag.edges)
    assert {e.relation for e in report.dag.edges} == {"SUPPORT", "CITED_IN"}
    order = TopologicalSorter({node: set() for node in ids})
    for edge in report.dag.edges:
        order.add(edge.target, edge.source)
    assert set(order.static_order()) == ids


@pytest.mark.parametrize("left,right", [
    ("Nova scored 85% on MMLU in 2024.", "Nova achieved 85.0 percent on MMLU in 2024."),
    ("Nova scores 85% on MMLU.", "Nova achieves 85.0 percent on MMLU."),
    ("Nova supported tools in 2024.", "Nova did support tools in 2024."),
    ("Nova latency was 250 ms in 2024.", "Nova latency was 0.25 s in 2024."),
    ("Nova scored 85% from 2024 to 2025.", "Nova achieved 85.0 percent from 2024 to 2025."),
    ("Nova responds in 250 ms.", "Nova responds in 0.25 s."),
])
def test_same_time_consensus_pipeline(left, right):
    result = run(doc("a", left), doc("b", right)).verification_result
    assert len(result.claims) == 1
    assert result.claims[0].status == ClaimStatus.VERIFIED
    assert result.claims[0].metrics.supporting_mass == 1.9
    assert all(cell.verdict == V.SUPPORT for cell in result.matrix)


@pytest.mark.parametrize("left,right", [
    ("Nova scored 85% on MMLU in 2024.", "Nova scored 80% on MMLU in 2024."),
    ("Nova scores 85% on MMLU.", "Nova does not score 85% on MMLU."),
    ("Nova scored 85% on MMLU.", "Nova didn't score 85% on MMLU."),
    ("Nova supported tools.", "Nova did not support tools."),
    ("Nova supports tools.", "Nova doesn't support tools."),
    ("Nova was available.", "Nova wasn't available."),
    ("Nova has scored 85%.", "Nova hasn't scored 85%."),
    ("Nova had 20 GB.", "Nova did not have 20 GB."),
    ("Nova supports tools.", "Nova fails to support tools."),
    ("Nova scored 85% on 2025/03/01.", "Nova scored 80% on 2025/03/01."),
    ("Nova scored 85% after 5 seconds.", "Nova scored 80% after 5 seconds."),
])
def test_same_time_conflict_pipeline(left, right):
    report = run(doc("a", left), doc("b", right))
    result = report.verification_result
    assert len(result.claims) == 2
    assert all(c.status == ClaimStatus.DISPUTED for c in result.claims)
    assert all(c.metrics.contradicting_mass == 0.95 for c in result.claims)
    assert sum(cell.verdict == V.CONTRADICT for cell in result.matrix) == 2
    assert sum(e.relation == "CONTRADICT" for e in report.dag.edges) == 2


@pytest.mark.parametrize("statement", [
    "Nova will support tools.",
    "Nova would support tools.",
    "Nova may support tools.",
    "If enabled, Nova supports tools.",
    "Nova supports tools unless disabled.",
    "Nova supports tools today.",
    "Nova supports tools last year.",
    "Nova supports tools 3 days ago.",
    "Nova supports tools during the next quarter.",
    "Nova supports tools during the last 5 years.",
    "Nova is currently available.",
    "Nova has not supported tools until 2024.",
    "Nova no longer supports tools.",
    "Nova scored between 80% and 85%.",
    "Nova scored 80-85%.",
    "Nova supports tools on 2025-01-01.",
])
def test_ambiguous_temporal_or_modal_claims_abstain(statement):
    # Relative times are not resolved using publication dates.
    a = doc("a", statement)
    b = doc("b", statement.swapcase())
    b.publish_date = "2026-12-19"
    result = run(a, b).verification_result
    assert not result.claims
    assert not result.matrix
