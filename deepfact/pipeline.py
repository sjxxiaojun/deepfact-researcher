"""Pipeline orchestrator for DeepFact Researcher.

Coordinates PlannerAgent, SearcherAgent, FactCheckerAgent, and SynthesizerAgent
into a sequential consensus verification workflow.
"""

from typing import List, Optional
from deepfact.agents.planner import PlannerAgent
from deepfact.agents.searcher import SearcherAgent
from deepfact.agents.fact_checker import FactCheckerAgent
from deepfact.agents.synthesizer import SynthesizerAgent
from deepfact.demo_checker import DemoFactChecker
from deepfact.mock_corpus import get_scenario
from deepfact.models import ResearchReport, SourceDocument
from deepfact.scoring import ScoringEngine


class DeepFactPipeline:
    """End-to-end multi-agent research and fact-checking pipeline."""

    def __init__(
        self,
        scenario_hint: str = "frontier_llm",
        custom_sources: Optional[List[SourceDocument]] = None,
        scoring_engine: Optional[ScoringEngine] = None,
    ):
        """Initialize the multi-agent consensus pipeline.

        Args:
            scenario_hint: Default scenario identifier for mock retrieval ('frontier_llm' or 'solid_state_battery').
            custom_sources: Optional list of custom SourceDocuments to override corpus.
            scoring_engine: Optional customized ScoringEngine instance.
        """
        self.scenario_hint = scenario_hint
        self.scoring_engine = scoring_engine or ScoringEngine()

        self.planner = PlannerAgent()
        self.searcher = SearcherAgent(
            corpus_scenario=scenario_hint,
            custom_corpus=custom_sources,
        )
        self.fact_checker = FactCheckerAgent(scoring_engine=self.scoring_engine)
        self.synthesizer = SynthesizerAgent()

    def run(
        self,
        query: Optional[str] = None,
        scenario_override: Optional[str] = None,
    ) -> ResearchReport:
        """Execute the complete multi-agent consensus verification workflow.

        Workflow:
            1. PlannerAgent decomposes query into atomic sub-questions.
            2. SearcherAgent retrieves authoritative evidence sources.
            3. FactCheckerAgent extracts atomic claims and builds N x M cross-verification matrix.
            4. SynthesizerAgent generates cited markdown dossier and builds Citation DAG.

        Args:
            query: Optional research query string. If None, uses scenario default.
            scenario_override: Optional override for scenario name.

        Returns:
            ResearchReport containing verified claims, matrix, dossier, and DAG.
        """
        scenario = scenario_override or self.scenario_hint

        # Stage 1: Planning
        custom = self.searcher.custom_corpus is not None
        plan = self.planner.plan(query=query, scenario_hint=None if custom else scenario)

        # Stage 2: Evidence Search & Ingestion
        sources = self.searcher.search(plan=plan, scenario_override=scenario)

        # Stage 3: Claim Extraction & Cross-Verification Matrix
        checker = self.fact_checker
        if not custom:
            checker = DemoFactChecker(
                self.scoring_engine,
                battery=get_scenario(scenario) is get_scenario("solid_state_battery"),
            )
        verification_result = checker.verify(sources=sources, plan=plan)

        # Stage 4: Synthesis & DAG Generation
        report = self.synthesizer.synthesize(
            plan=plan,
            sources=sources,
            claims=verification_result.claims,
            verification_result=verification_result,
        )

        return report
