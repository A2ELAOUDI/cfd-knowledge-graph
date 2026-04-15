"""Tests for the SPARQL query functions.

All tests use the bundled ontology and require no API key or internet access.
"""

from __future__ import annotations

import pytest
from pathlib import Path

from knowledge_graph.sparql_queries import (
    _reset_graph,
    find_solver_for_phenomenon,
    find_common_errors_for_solver,
    get_fix_for_error,
    recommend_schemes_for_case,
    get_parameters_for_porous_media,
    get_error_fix_chain_for_solver,
    list_all_solvers,
    list_all_errors,
)

REPO_ROOT = Path(__file__).parent.parent
TTL_PATH = REPO_ROOT / "ontology" / "cfd_ontology.ttl"


@pytest.fixture(autouse=True)
def reset_cached_graph():
    """Ensure a fresh graph load for each test to avoid state leakage."""
    _reset_graph()
    yield
    _reset_graph()


# ── find_solver_for_phenomenon ────────────────────────────────────────────────

class TestFindSolverForPhenomenon:
    def test_vof_returns_interfoam(self):
        rows = find_solver_for_phenomenon("VOF_multiphase", TTL_PATH)
        solver_names = [r.get("solver", "") for r in rows]
        assert any("interFoam" in s for s in solver_names), (
            f"interFoam not found for VOF_multiphase. Got: {solver_names}"
        )

    def test_rans_returns_simplefoam(self):
        rows = find_solver_for_phenomenon("RANS_turbulence", TTL_PATH)
        solver_names = [r.get("solver", "") for r in rows]
        assert any("simpleFoam" in s for s in solver_names), (
            f"simpleFoam not found for RANS_turbulence. Got: {solver_names}"
        )

    def test_returns_list_of_dicts(self):
        rows = find_solver_for_phenomenon("VOF_multiphase", TTL_PATH)
        assert isinstance(rows, list)
        for r in rows:
            assert isinstance(r, dict)

    def test_unknown_phenomenon_returns_empty(self):
        rows = find_solver_for_phenomenon("NonExistentPhenomenon", TTL_PATH)
        assert rows == []

    def test_species_transport_returns_fluent_solver(self):
        rows = find_solver_for_phenomenon("SpeciesTransport", TTL_PATH)
        solver_names = [r.get("solver", "") for r in rows]
        assert any("fluent" in s.lower() for s in solver_names), (
            f"Fluent solver not found for SpeciesTransport. Got: {solver_names}"
        )

    def test_result_has_label_or_solver(self):
        rows = find_solver_for_phenomenon("VOF_multiphase", TTL_PATH)
        assert len(rows) > 0
        for r in rows:
            assert r.get("label") or r.get("solver"), f"Row missing identifier: {r}"


# ── find_common_errors_for_solver ─────────────────────────────────────────────

class TestFindCommonErrorsForSolver:
    def test_interfoam_has_errors(self):
        rows = find_common_errors_for_solver("interFoam", TTL_PATH)
        assert len(rows) > 0

    def test_interfoam_errors_include_fpe(self):
        rows = find_common_errors_for_solver("interFoam", TTL_PATH)
        error_names = [r.get("error", "") for r in rows]
        assert any("FPE" in e or "divergence" in e.lower() for e in error_names), (
            f"FPE_divergence not found for interFoam. Got: {error_names}"
        )

    def test_simplefoam_has_errors(self):
        rows = find_common_errors_for_solver("simpleFoam", TTL_PATH)
        assert len(rows) > 0

    def test_unknown_solver_returns_empty(self):
        rows = find_common_errors_for_solver("nonexistentSolver", TTL_PATH)
        assert rows == []

    def test_result_has_threshold_for_some_errors(self):
        rows = find_common_errors_for_solver("interFoam", TTL_PATH)
        # At least one error should have a residual threshold
        thresholds = [r.get("threshold", "") for r in rows if r.get("threshold")]
        assert len(thresholds) > 0


# ── get_fix_for_error ─────────────────────────────────────────────────────────

class TestGetFixForError:
    def test_fpe_divergence_has_fixes(self):
        rows = get_fix_for_error("FPE_divergence", TTL_PATH)
        assert len(rows) > 0

    def test_fpe_fixes_include_reduce_maxco(self):
        rows = get_fix_for_error("FPE_divergence", TTL_PATH)
        fix_names = [r.get("fix", "") for r in rows]
        assert any("ReduceMaxCo" in f for f in fix_names), (
            f"ReduceMaxCo not found for FPE_divergence. Got: {fix_names}"
        )

    def test_species_plateau_has_fixes(self):
        rows = get_fix_for_error("SpeciesPlateau", TTL_PATH)
        assert len(rows) > 0

    def test_species_plateau_fixes_include_urf(self):
        rows = get_fix_for_error("SpeciesPlateau", TTL_PATH)
        fix_names = [r.get("fix", "") for r in rows]
        assert any("URF" in f or "ReduceURF" in f for f in fix_names), (
            f"ReduceURF not found for SpeciesPlateau. Got: {fix_names}"
        )

    def test_pressure_oscillation_has_fixes(self):
        rows = get_fix_for_error("PressureOscillation", TTL_PATH)
        assert len(rows) > 0

    def test_unknown_error_returns_empty(self):
        rows = get_fix_for_error("NonExistentError", TTL_PATH)
        assert rows == []

    def test_result_has_comment(self):
        rows = get_fix_for_error("FPE_divergence", TTL_PATH)
        for r in rows:
            assert r.get("comment"), f"Fix row missing comment: {r}"


# ── recommend_schemes_for_case ────────────────────────────────────────────────

class TestRecommendSchemesForCase:
    def test_vof_has_schemes(self):
        rows = recommend_schemes_for_case("VOF_multiphase", TTL_PATH)
        assert len(rows) > 0

    def test_vof_includes_vanleer(self):
        rows = recommend_schemes_for_case("VOF_multiphase", TTL_PATH)
        scheme_names = [r.get("scheme", "") for r in rows]
        assert any("vanLeer" in s for s in scheme_names), (
            f"vanLeer not found for VOF_multiphase. Got: {scheme_names}"
        )

    def test_multiphaseflow_has_euler(self):
        rows = recommend_schemes_for_case("MultiphaseFlow", TTL_PATH)
        scheme_names = [r.get("scheme", "") for r in rows]
        assert any("Euler" in s for s in scheme_names), (
            f"Euler_ddt not found for MultiphaseFlow. Got: {scheme_names}"
        )

    def test_rans_has_schemes(self):
        rows = recommend_schemes_for_case("RANS_turbulence", TTL_PATH)
        assert len(rows) > 0

    def test_unknown_phenomenon_returns_empty(self):
        rows = recommend_schemes_for_case("NonExistentPhenomenon", TTL_PATH)
        assert rows == []

    def test_returns_list_of_dicts(self):
        rows = recommend_schemes_for_case("RANS_turbulence", TTL_PATH)
        assert isinstance(rows, list)
        if rows:
            assert isinstance(rows[0], dict)


# ── get_parameters_for_porous_media ──────────────────────────────────────────

class TestGetParametersForPorousMedia:
    def test_returns_nonempty(self):
        rows = get_parameters_for_porous_media(TTL_PATH)
        assert len(rows) > 0

    def test_includes_porosity(self):
        rows = get_parameters_for_porous_media(TTL_PATH)
        param_names = [r.get("param_name", "") for r in rows]
        assert "porosity" in param_names, f"porosity not found. Got: {param_names}"

    def test_includes_viscous_resistance(self):
        rows = get_parameters_for_porous_media(TTL_PATH)
        param_names = [r.get("param_name", "") for r in rows]
        assert "D" in param_names, f"Viscous resistance D not found. Got: {param_names}"

    def test_includes_inertial_resistance(self):
        rows = get_parameters_for_porous_media(TTL_PATH)
        param_names = [r.get("param_name", "") for r in rows]
        assert "F" in param_names, f"Inertial resistance F not found. Got: {param_names}"

    def test_all_rows_have_param_name(self):
        rows = get_parameters_for_porous_media(TTL_PATH)
        for r in rows:
            assert r.get("param_name"), f"Row missing param_name: {r}"

    def test_all_rows_have_param_value(self):
        rows = get_parameters_for_porous_media(TTL_PATH)
        for r in rows:
            assert r.get("param_value"), f"Row missing param_value: {r}"


# ── get_error_fix_chain_for_solver ────────────────────────────────────────────

class TestGetErrorFixChainForSolver:
    def test_interfoam_returns_chain(self):
        rows = get_error_fix_chain_for_solver("interFoam", TTL_PATH)
        assert len(rows) > 0

    def test_chain_has_both_error_and_fix(self):
        rows = get_error_fix_chain_for_solver("interFoam", TTL_PATH)
        for r in rows:
            assert r.get("error") or r.get("error_label"), f"Row missing error: {r}"
            assert r.get("fix") or r.get("fix_label"), f"Row missing fix: {r}"

    def test_fluent_solver_chain(self):
        rows = get_error_fix_chain_for_solver("fluent_species_solver", TTL_PATH)
        assert len(rows) > 0

    def test_unknown_solver_returns_empty(self):
        rows = get_error_fix_chain_for_solver("unknownSolver", TTL_PATH)
        assert rows == []


# ── list_all_solvers / list_all_errors ────────────────────────────────────────

class TestListQueries:
    def test_list_all_solvers_nonempty(self):
        rows = list_all_solvers(TTL_PATH)
        assert len(rows) >= 4

    def test_list_all_solvers_has_interfoam(self):
        rows = list_all_solvers(TTL_PATH)
        labels = [r.get("label", "") + r.get("solver", "") for r in rows]
        assert any("interFoam" in l for l in labels)

    def test_list_all_errors_nonempty(self):
        rows = list_all_errors(TTL_PATH)
        assert len(rows) >= 3

    def test_list_all_errors_has_species_plateau(self):
        rows = list_all_errors(TTL_PATH)
        labels = [r.get("label", "") + r.get("error", "") for r in rows]
        assert any("Plateau" in l or "plateau" in l.lower() for l in labels)
