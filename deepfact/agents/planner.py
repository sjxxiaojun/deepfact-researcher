"""PlannerAgent for DeepFact Researcher.

Decomposes complex research queries into atomic sub-questions, identifies
focal entities, and generates targeted search query strategies.
"""

import re
from typing import List, Optional
from deepfact.models import ResearchPlan
from deepfact.mock_corpus import get_scenario


class PlannerAgent:
    """Decomposes research queries into structured research plans."""

    def __init__(self, name: str = "PlannerAgent"):
        self.name = name

    def plan(self, query: Optional[str] = None, scenario_hint: Optional[str] = "frontier_llm") -> ResearchPlan:
        """Generate a structured research plan from a query.

        Args:
            query: The user research query. If None, uses default scenario topic.
            scenario_hint: Hint if query matches pre-packaged corpus.

        Returns:
            ResearchPlan with sub-questions, search queries, and target entities.
        """
        if scenario_hint is None:
            topic = (query or "").strip() or "Supplied evidence"
            return ResearchPlan(
                topic=topic, sub_questions=[topic], search_queries=[topic],
                target_entities=self._extract_entities(topic),
            )
        scenario = get_scenario(scenario_hint)
        effective_query = query.strip() if query and query.strip() else scenario["default_query"]

        # 1. Entity Extraction
        entities = self._extract_entities(effective_query)

        # 2. Sub-question decomposition
        sub_questions = self._decompose_query(effective_query, scenario)

        # 3. Search query generation
        search_queries = self._generate_search_queries(effective_query, sub_questions, entities)

        return ResearchPlan(
            topic=effective_query,
            sub_questions=sub_questions,
            search_queries=search_queries,
            target_entities=entities,
        )

    def _extract_entities(self, query: str) -> List[str]:
        """Extract key named entities, benchmarks, and technical terms."""
        entities = []
        # Pattern for model names, benchmarks, chemicals, or capitalized technical phrases
        tech_patterns = [
            r"\b[A-Z][A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b",  # Nexus-100B, VoltSolid-Gen3
            r"\b(?:MMLU|HELM|GSM8K|MATH|HumanEval|PPAP|NREL|DOE|MoU)\b",  # Standards
            r"\b(?:solid-state|lithium[- ](?:silicon|dendrites?)|electrolyte)\b",
            r"\b(?:compute|H100|GPU|FLOPs?|contamination)\b",
        ]
        for pattern in tech_patterns:
            matches = re.findall(pattern, query, re.IGNORECASE)
            for m in matches:
                clean_m = m.strip()
                if clean_m and clean_m not in entities:
                    entities.append(clean_m)

        if not entities:
            # Fallback to capital words
            words = [w for w in query.split() if w[0].isupper() and len(w) > 2]
            entities = words[:4] if words else ["Core Technology"]

        return entities

    def _decompose_query(self, query: str, scenario: dict) -> List[str]:
        """Decompose query into 3-4 structured sub-questions."""
        # If scenario matches query theme, return tailored sub-questions
        query_lower = query.lower()
        if "nexus-100b" in query_lower:
            return [
                "Did Nexus-100B genuinely achieve 85.2% accuracy on the standardized MMLU benchmark?",
                "Was the model pre-trained with total compute expenses under $500,000?",
                "Is the pre-training dataset completely free of test-set data contamination?",
            ]
        elif "voltsolid-gen3" in query_lower:
            return [
                "Does VoltSolid-Gen3 achieve 550 Wh/kg gravimetric energy density?",
                "Can the cell charge to 80% in 15 minutes without lithium dendrite formation?",
                "Is VoltSolid ready for high-volume commercial automotive deployment by Q4 2026?",
            ]

        # Generic decomposition for arbitrary queries
        clauses = [c.strip() for c in re.split(r"[,;?]| and ", query) if len(c.strip()) > 8]
        if len(clauses) >= 2:
            return [f"What is the verified evidence regarding {c}?" for c in clauses[:3]]

        return [
            f"What are the verified quantitative performance claims for {query}?",
            f"What are the independently audited economic and resource costs for {query}?",
            f"What are the reported failure modes, safety risks, or integrity audits?",
        ]

    def _generate_search_queries(
        self,
        query: str,
        sub_questions: List[str],
        entities: List[str],
    ) -> List[str]:
        """Generate targeted retrieval query strings."""
        queries = []
        entity_str = " ".join(entities[:2]) if entities else "technology"

        for sq in sub_questions:
            # Strip question framing
            core = re.sub(r"^(?:Did|Was|Is|Does|Can|What are|What is)\s+", "", sq, flags=re.IGNORECASE)
            core = core.rstrip("?").strip()
            queries.append(f"{entity_str} {core} empirical evaluation audit")

        return queries
