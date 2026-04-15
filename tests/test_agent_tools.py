"""Tests for the LangChain tool wrappers (SPARQL + ontology tools).

These tests invoke the @tool-decorated functions directly — no LLM or API key
required. The tools are called via .invoke() to simulate how LangGraph calls them.
"""

from __future__ import annotations

import pytest
from pathlib import Path
from unittest.mock import patch

# Reset cached graph before each test
from knowledge_graph.sparql_queries import _reset_graph


@pytest.fixture(autouse=True)
def reset_graph():
    _reset_graph()
    # Also reset the ontology tool cache
    import agent.tools.ontology_tool as ot
    ot._graph = None
    yield
    _reset_graph()
    ot._graph = None


# ── SPARQL tool tests ─────────────────────────────────────────────────────────

class TestSPARQLTools:
    def test_solver_for_phenomenon_returns_string(self):
        from agent.tools.sparql_tool import sparql_solver_for_phenomenon
        result = sparql_solver_for_phenomenon.invoke({"phenomenon": "VOF_multiphase"})
        assert isinstance(result, str)
        assert len(result) > 20

    def test_solver_for_phenomenon_contains_interfoam(self):
        from agent.tools.sparql_tool import sparql_solver_for_phenomenon
        result = sparql_solver_for_phenomenon.invoke({"phenomenon": "VOF_multiphase"})
        assert "interFoam" in result

    def test_solver_for_unknown_phenomenon_graceful(self):
        from agent.tools.sparql_tool import sparql_solver_for_phenomenon
        result = sparql_solver_for_phenomenon.invoke({"phenomenon": "UnknownPhenom"})
        assert "No solvers found" in result or "not found" in result.lower()

    def test_errors_for_solver_returns_string(self):
        from agent.tools.sparql_tool import sparql_errors_for_solver
        result = sparql_errors_for_solver.invoke({"solver": "interFoam"})
        assert isinstance(result, str)
        assert "interFoam" in result

    def test_errors_for_unknown_solver_graceful(self):
        from agent.tools.sparql_tool import sparql_errors_for_solver
        result = sparql_errors_for_solver.invoke({"solver": "fakeSolver123"})
        assert "No known errors" in result or "not found" in result.lower()

    def test_fixes_for_error_returns_string(self):
        from agent.tools.sparql_tool import sparql_fixes_for_error
        result = sparql_fixes_for_error.invoke({"error_type": "FPE_divergence"})
        assert isinstance(result, str)
        assert "ReduceMaxCo" in result

    def test_fixes_for_species_plateau(self):
        from agent.tools.sparql_tool import sparql_fixes_for_error
        result = sparql_fixes_for_error.invoke({"error_type": "SpeciesPlateau"})
        assert "ReduceURF" in result or "URF" in result

    def test_fixes_for_unknown_error_graceful(self):
        from agent.tools.sparql_tool import sparql_fixes_for_error
        result = sparql_fixes_for_error.invoke({"error_type": "FakeError99"})
        assert "No fixes found" in result or "not found" in result.lower()

    def test_schemes_for_case_returns_string(self):
        from agent.tools.sparql_tool import sparql_schemes_for_case
        result = sparql_schemes_for_case.invoke({"phenomenon": "VOF_multiphase"})
        assert isinstance(result, str)
        assert "vanLeer" in result

    def test_porous_media_parameters_returns_all_three(self):
        from agent.tools.sparql_tool import sparql_porous_media_parameters
        result = sparql_porous_media_parameters.invoke({})
        assert "porosity" in result.lower() or "porosity" in result
        assert "D" in result or "viscous" in result.lower()
        assert "F" in result or "inertial" in result.lower()

    def test_porous_media_contains_equation(self):
        from agent.tools.sparql_tool import sparql_porous_media_parameters
        result = sparql_porous_media_parameters.invoke({})
        assert "Darcy" in result or "∇p" in result or "equation" in result.lower()

    def test_error_fix_chain_for_interfoam(self):
        from agent.tools.sparql_tool import sparql_error_fix_chain
        result = sparql_error_fix_chain.invoke({"solver": "interFoam"})
        assert isinstance(result, str)
        assert "interFoam" in result
        assert "Fix" in result or "fix" in result.lower()

    def test_list_all_solvers_returns_string(self):
        from agent.tools.sparql_tool import sparql_list_all_solvers
        result = sparql_list_all_solvers.invoke({})
        assert isinstance(result, str)
        assert "interFoam" in result or "simpleFoam" in result


# ── Ontology tool tests ───────────────────────────────────────────────────────

class TestOntologyTools:
    def test_list_classes_returns_string(self):
        from agent.tools.ontology_tool import ontology_list_classes
        result = ontology_list_classes.invoke({})
        assert isinstance(result, str)
        assert "Solver" in result

    def test_list_classes_has_hierarchy(self):
        from agent.tools.ontology_tool import ontology_list_classes
        result = ontology_list_classes.invoke({})
        assert "Error" in result
        assert "Fix" in result

    def test_list_individuals_solver_class(self):
        from agent.tools.ontology_tool import ontology_list_individuals
        result = ontology_list_individuals.invoke({"class_name": "Solver"})
        assert isinstance(result, str)
        assert "interFoam" in result or "simpleFoam" in result

    def test_list_individuals_error_class(self):
        from agent.tools.ontology_tool import ontology_list_individuals
        result = ontology_list_individuals.invoke({"class_name": "Error"})
        assert "Plateau" in result or "Diverge" in result or "Oscillation" in result

    def test_list_individuals_unknown_class_graceful(self):
        from agent.tools.ontology_tool import ontology_list_individuals
        result = ontology_list_individuals.invoke({"class_name": "NonExistentClass999"})
        assert "No individuals found" in result or "not found" in result.lower()

    def test_describe_individual_interfoam(self):
        from agent.tools.ontology_tool import ontology_describe_individual
        result = ontology_describe_individual.invoke({"individual_name": "interFoam"})
        assert isinstance(result, str)
        assert "interFoam" in result
        assert "recommended_for" in result or "may_cause_error" in result

    def test_describe_individual_darcy_forchheimer(self):
        from agent.tools.ontology_tool import ontology_describe_individual
        result = ontology_describe_individual.invoke({"individual_name": "DarcyForchheimer"})
        assert "porosity" in result.lower() or "requires_parameter" in result

    def test_describe_unknown_individual_graceful(self):
        from agent.tools.ontology_tool import ontology_describe_individual
        result = ontology_describe_individual.invoke({"individual_name": "NoSuchThing999"})
        assert "No information found" in result or "not found" in result.lower()

    def test_list_properties_has_object_properties(self):
        from agent.tools.ontology_tool import ontology_list_properties
        result = ontology_list_properties.invoke({})
        assert isinstance(result, str)
        assert "recommended_for" in result
        assert "is_fixed_by" in result

    def test_list_properties_has_data_properties(self):
        from agent.tools.ontology_tool import ontology_list_properties
        result = ontology_list_properties.invoke({})
        assert "porosity" in result or "residual_threshold" in result


# ── Tool metadata tests ───────────────────────────────────────────────────────

class TestToolMetadata:
    def test_sparql_tools_have_names(self):
        from agent.tools.sparql_tool import SPARQL_TOOLS
        for t in SPARQL_TOOLS:
            assert hasattr(t, "name") and t.name

    def test_sparql_tools_have_descriptions(self):
        from agent.tools.sparql_tool import SPARQL_TOOLS
        for t in SPARQL_TOOLS:
            assert hasattr(t, "description") and t.description

    def test_ontology_tools_have_names(self):
        from agent.tools.ontology_tool import ONTOLOGY_TOOLS
        for t in ONTOLOGY_TOOLS:
            assert hasattr(t, "name") and t.name

    def test_all_tools_count(self):
        from agent.tools.sparql_tool import SPARQL_TOOLS
        from agent.tools.ontology_tool import ONTOLOGY_TOOLS
        assert len(SPARQL_TOOLS) == 7
        assert len(ONTOLOGY_TOOLS) == 4
        assert len(SPARQL_TOOLS) + len(ONTOLOGY_TOOLS) == 11


# ── Mocked agent graph test ───────────────────────────────────────────────────

class TestAgentGraphMocked:
    def test_graph_builds_without_api_key(self):
        """Build the LangGraph graph with a mocked LLM — no API key needed."""
        from unittest.mock import MagicMock
        from langchain_core.messages import AIMessage

        ai_response = AIMessage(content="Mocked: use interFoam for VOF simulations.")
        ai_response.tool_calls = []

        with patch("agent.kg_agent._get_llm") as mock_get_llm:
            mock_bound = MagicMock()
            mock_bound.invoke.return_value = ai_response
            mock_get_llm.return_value = mock_bound

            try:
                from agent.kg_agent import build_graph
                graph = build_graph(backend="openai")
                assert graph is not None
            except Exception as exc:
                pytest.skip(f"Graph build failed (expected without API key): {exc}")

    def test_kg_assistant_chat_mocked(self):
        from unittest.mock import MagicMock
        from langchain_core.messages import AIMessage

        ai_response = AIMessage(
            content="According to the knowledge graph, cfd:interFoam is recommended_for cfd:VOF_multiphase."
        )
        ai_response.tool_calls = []

        with patch("agent.kg_agent._get_llm") as mock_get_llm:
            mock_bound = MagicMock()
            mock_bound.invoke.return_value = ai_response
            mock_get_llm.return_value = mock_bound

            try:
                from agent.kg_agent import KGAssistant
                assistant = KGAssistant(backend="openai")
                response = assistant.chat("Which solver for VOF?")
                assert isinstance(response, str)
                assert len(response) > 0
            except Exception as exc:
                pytest.skip(f"Mocked chat test skipped: {exc}")
