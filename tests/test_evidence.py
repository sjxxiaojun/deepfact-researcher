"""Synthetic model measurements only. No network or model calls."""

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
