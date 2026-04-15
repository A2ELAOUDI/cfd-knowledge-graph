"""Tests for loading and inspecting the CFD OWL2 ontology with rdflib.

All tests run without an API key or internet connection — only rdflib and
the bundled .ttl file are required.
"""

from __future__ import annotations

import pytest
from pathlib import Path
from rdflib import Graph, Namespace, RDF, RDFS, OWL, URIRef

REPO_ROOT = Path(__file__).parent.parent
TTL_PATH = REPO_ROOT / "ontology" / "cfd_ontology.ttl"

CFD = Namespace("http://cfd-ontology.org/cfd#")


@pytest.fixture(scope="module")
def g() -> Graph:
    """Load the ontology once per test module."""
    graph = Graph()
    graph.parse(str(TTL_PATH), format="turtle")
    return graph


# ── File existence ────────────────────────────────────────────────────────────

class TestOntologyFile:
    def test_ttl_file_exists(self):
        assert TTL_PATH.exists(), f"Ontology file not found: {TTL_PATH}"

    def test_ttl_not_empty(self):
        assert TTL_PATH.stat().st_size > 1000


# ── Graph loading ─────────────────────────────────────────────────────────────

class TestGraphLoading:
    def test_parses_without_error(self, g: Graph):
        assert g is not None

    def test_has_triples(self, g: Graph):
        assert len(g) > 50

    def test_ontology_declaration(self, g: Graph):
        ont = URIRef("http://cfd-ontology.org/cfd")
        found = any(True for _ in g.triples((ont, RDF.type, OWL.Ontology)))
        assert found, "Missing owl:Ontology declaration"


# ── Class hierarchy ───────────────────────────────────────────────────────────

class TestClassHierarchy:
    def test_solver_class_exists(self, g: Graph):
        assert (CFD.Solver, RDF.type, OWL.Class) in g

    def test_error_class_exists(self, g: Graph):
        assert (CFD.Error, RDF.type, OWL.Class) in g

    def test_fix_class_exists(self, g: Graph):
        assert (CFD.Fix, RDF.type, OWL.Class) in g

    def test_multiphase_solver_subclass(self, g: Graph):
        assert (CFD.MultiphaseSolver, RDFS.subClassOf, CFD.TransientSolver) in g

    def test_transient_solver_subclass(self, g: Graph):
        assert (CFD.TransientSolver, RDFS.subClassOf, CFD.Solver) in g

    def test_divergence_error_subclass(self, g: Graph):
        assert (CFD.DivergenceError, RDFS.subClassOf, CFD.Error) in g

    def test_convergence_plateau_subclass(self, g: Graph):
        assert (CFD.ConvergencePlateau, RDFS.subClassOf, CFD.Error) in g

    def test_openfoam_case_subclass(self, g: Graph):
        assert (CFD.OpenFOAMCase, RDFS.subClassOf, CFD.CFDSimulation) in g

    def test_fluent_case_subclass(self, g: Graph):
        assert (CFD.FluentCase, RDFS.subClassOf, CFD.CFDSimulation) in g


# ── Object properties ─────────────────────────────────────────────────────────

class TestObjectProperties:
    _expected_props = [
        "uses_solver",
        "has_boundary_condition",
        "models_phenomenon",
        "uses_scheme",
        "may_cause_error",
        "is_fixed_by",
        "requires_parameter",
        "recommended_for",
        "appropriate_for",
    ]

    def test_all_object_properties_declared(self, g: Graph):
        for prop in self._expected_props:
            uri = CFD[prop]
            found = any(True for _ in g.triples((uri, RDF.type, OWL.ObjectProperty)))
            assert found, f"Missing object property: cfd:{prop}"

    def test_is_fixed_by_has_domain(self, g: Graph):
        domains = list(g.objects(CFD.is_fixed_by, RDFS.domain))
        assert len(domains) > 0

    def test_recommended_for_has_range(self, g: Graph):
        ranges = list(g.objects(CFD.recommended_for, RDFS.range))
        assert len(ranges) > 0


# ── Data properties ───────────────────────────────────────────────────────────

class TestDataProperties:
    _expected_props = [
        "residual_threshold",
        "porosity",
        "viscous_resistance",
        "inertial_resistance",
        "max_courant_number",
        "under_relaxation_factor",
    ]

    def test_all_data_properties_declared(self, g: Graph):
        for prop in self._expected_props:
            uri = CFD[prop]
            found = any(True for _ in g.triples((uri, RDF.type, OWL.DatatypeProperty)))
            assert found, f"Missing data property: cfd:{prop}"


# ── Named individuals ─────────────────────────────────────────────────────────

class TestNamedIndividuals:
    _expected_solvers = ["interFoam", "simpleFoam", "pimpleFoam", "rhoPimpleFoam"]
    _expected_schemes = ["vanLeer", "linearUpwind", "Euler_ddt", "GaussLinear"]
    _expected_errors = ["FPE_divergence", "HighCourantNumber", "PressureOscillation", "SpeciesPlateau"]
    _expected_fixes = ["ReduceMaxCo", "ReduceTimeStep", "SwitchSolverPCG", "ReduceURF"]

    def _is_individual(self, g: Graph, name: str) -> bool:
        uri = CFD[name]
        return any(True for _ in g.triples((uri, RDF.type, OWL.NamedIndividual)))

    def test_solvers_exist(self, g: Graph):
        for s in self._expected_solvers:
            assert self._is_individual(g, s), f"Missing individual: cfd:{s}"

    def test_schemes_exist(self, g: Graph):
        for s in self._expected_schemes:
            assert self._is_individual(g, s), f"Missing individual: cfd:{s}"

    def test_errors_exist(self, g: Graph):
        for e in self._expected_errors:
            assert self._is_individual(g, e), f"Missing individual: cfd:{e}"

    def test_fixes_exist(self, g: Graph):
        for f in self._expected_fixes:
            assert self._is_individual(g, f), f"Missing individual: cfd:{f}"

    def test_limestone_case_exists(self, g: Graph):
        assert self._is_individual(g, "LimestoneContactorCase")

    def test_dambreak_case_exists(self, g: Graph):
        assert self._is_individual(g, "DamBreakCase")

    def test_darcy_forchheimer_exists(self, g: Graph):
        assert self._is_individual(g, "DarcyForchheimer")


# ── Key relationships ─────────────────────────────────────────────────────────

class TestKeyRelationships:
    def test_interfoam_recommended_for_vof(self, g: Graph):
        assert (CFD.interFoam, CFD.recommended_for, CFD.VOF_multiphase) in g

    def test_interfoam_may_cause_fpe(self, g: Graph):
        assert (CFD.interFoam, CFD.may_cause_error, CFD.FPE_divergence) in g

    def test_fpe_fixed_by_reduce_maxco(self, g: Graph):
        assert (CFD.FPE_divergence, CFD.is_fixed_by, CFD.ReduceMaxCo) in g

    def test_species_plateau_fixed_by_urf(self, g: Graph):
        assert (CFD.SpeciesPlateau, CFD.is_fixed_by, CFD.ReduceURF) in g

    def test_vanleer_appropriate_for_vof(self, g: Graph):
        assert (CFD.vanLeer, CFD.appropriate_for, CFD.VOF_multiphase) in g

    def test_darcy_requires_viscous_resistance(self, g: Graph):
        assert (CFD.DarcyForchheimer, CFD.requires_parameter, CFD.param_viscous_resistance) in g

    def test_dambreak_uses_interfoam(self, g: Graph):
        assert (CFD.DamBreakCase, CFD.uses_solver, CFD.interFoam) in g

    def test_limestone_uses_fluent_solver(self, g: Graph):
        assert (CFD.LimestoneContactorCase, CFD.uses_solver, CFD.fluent_species_solver) in g

    def test_limestone_models_porous_media(self, g: Graph):
        assert (CFD.LimestoneContactorCase, CFD.models_phenomenon, CFD.DarcyForchheimer) in g


# ── Data property values ──────────────────────────────────────────────────────

class TestDataPropertyValues:
    def test_darcy_porosity_value(self, g: Graph):
        vals = list(g.objects(CFD.DarcyForchheimer, CFD.porosity))
        assert len(vals) == 1
        assert abs(float(vals[0]) - 0.45) < 1e-6

    def test_species_plateau_threshold(self, g: Graph):
        vals = list(g.objects(CFD.SpeciesPlateau, CFD.residual_threshold))
        assert len(vals) == 1
        assert abs(float(vals[0]) - 1e-4) < 1e-9

    def test_all_individuals_have_labels(self, g: Graph):
        """Check that all named individuals have rdfs:label."""
        missing = []
        for s, _, _ in g.triples((None, RDF.type, OWL.NamedIndividual)):
            if isinstance(s, URIRef) and "cfd-ontology" in str(s):
                labels = list(g.objects(s, RDFS.label))
                if not labels:
                    missing.append(str(s).split("#")[-1])
        assert not missing, f"Individuals missing rdfs:label: {missing}"
