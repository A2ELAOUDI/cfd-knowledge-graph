"""Populate the CFD ontology with scenario-specific RDF triples.

This script:
1. Loads the base ontology (cfd_ontology.ttl)
2. Adds scenario-specific individuals and relationships for the dam-break
   and limestone contactor use-cases
3. Serialises the enriched graph to ``ontology/cfd_ontology_populated.ttl``

Run from the repo root::

    python -m knowledge_graph.populate_graph

Optionally pass ``--output PATH`` to save to a different file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, XSD, URIRef

# ── Namespace ────────────────────────────────────────────────────────────────

CFD = Namespace("http://cfd-ontology.org/cfd#")

REPO_ROOT = Path(__file__).parent.parent
ONTOLOGY_IN = REPO_ROOT / "ontology" / "cfd_ontology.ttl"
ONTOLOGY_OUT = REPO_ROOT / "ontology" / "cfd_ontology_populated.ttl"


# ── Helpers ──────────────────────────────────────────────────────────────────

def _load_base(path: Path) -> Graph:
    """Parse the base ontology and bind the cfd: prefix."""
    g = Graph()
    g.parse(str(path), format="turtle")
    g.bind("cfd", CFD)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)
    return g


def _named_individual(g: Graph, uri: URIRef, rdf_type: URIRef, label: str, comment: str) -> None:
    """Add a named individual triple set."""
    g.add((uri, RDF.type, OWL.NamedIndividual))
    g.add((uri, RDF.type, rdf_type))
    g.add((uri, RDFS.label, Literal(label)))
    g.add((uri, RDFS.comment, Literal(comment)))


# ── Scenario 1: Dam-break refinement ────────────────────────────────────────

def _add_dambreak_scenario(g: Graph) -> None:
    """Add extended triples for the dam-break OpenFOAM case."""

    # Additional inlet / outlet BCs used in the case
    zero_gradient = CFD.zeroGradient_outlet
    _named_individual(
        g, zero_gradient, CFD.OutletBC,
        "zeroGradient Outlet",
        "Zero-gradient boundary condition for all fields at the open outlet in the dam-break channel.",
    )

    atmosphere_bc = CFD.atmosphere_patch
    _named_individual(
        g, atmosphere_bc, CFD.OutletBC,
        "Atmosphere Patch",
        "Top-open boundary treated as totalPressure for p_rgh and pressureInletOutletVelocity for U.",
    )

    fixed_walls = CFD.no_slip_walls
    _named_individual(
        g, fixed_walls, CFD.WallBC,
        "No-Slip Walls",
        "No-slip velocity (fixedValue 0) and smooth-wall kqRWallFunction for the channel walls.",
    )

    # Link BCs to the dam-break case
    g.add((CFD.DamBreakCase, CFD.has_boundary_condition, zero_gradient))
    g.add((CFD.DamBreakCase, CFD.has_boundary_condition, atmosphere_bc))
    g.add((CFD.DamBreakCase, CFD.has_boundary_condition, fixed_walls))

    # Specific error observed with maxCo=0.9 (too high)
    high_co_error = CFD.DamBreak_HighCo_Error
    _named_individual(
        g, high_co_error, CFD.CourantNumberViolation,
        "Dam-Break High Courant Error",
        "maxCo=0.9 causes GAMG linear solver to stall (1000 iterations) between t=0.3 and t=0.6, "
        "then diverges at t=0.67 with NaN/Inf residuals in Ux.",
    )
    g.add((high_co_error, CFD.residual_threshold, Literal(float("inf"), datatype=XSD.float)))
    g.add((high_co_error, CFD.is_fixed_by, CFD.ReduceMaxCo))
    g.add((CFD.DamBreakCase, CFD.models_phenomenon, CFD.HighCourantNumber))

    # Add Reynolds number data property to the dam-break case
    g.add((CFD.DamBreakCase, CFD.Reynolds_number, Literal(1.5e5, datatype=XSD.float)))


# ── Scenario 2: Limestone contactor refinement ──────────────────────────────

def _add_limestone_scenario(g: Graph) -> None:
    """Add extended triples for the limestone contactor Fluent case."""

    # UDF-specific error: species plateau at 1e-4
    species_stall = CFD.Limestone_SpeciesPlateau
    _named_individual(
        g, species_stall, CFD.ConvergencePlateau,
        "Limestone Species Plateau at 1e-4",
        "CO₂, Ca²⁺, and HCO₃⁻ residuals stall at ~1.006e-4 from iteration 280 onwards. "
        "Continuity and velocity converge to 1e-12. Root cause: explicit source-term coupling "
        "in DEFINE_SOURCE UDFs — the equilibrium Jacobian is not linearised, causing stiff "
        "iteration-to-iteration residual oscillation that settles at a false plateau.",
    )
    g.add((species_stall, CFD.residual_threshold, Literal(1.0e-4, datatype=XSD.float)))
    g.add((species_stall, CFD.is_fixed_by, CFD.ReduceURF))
    g.add((species_stall, CFD.is_fixed_by, CFD.ImproveSpeciesCoupling))
    g.add((CFD.LimestoneContactorCase, CFD.models_phenomenon, CFD.ConvergencePlateau))

    # Mass-transfer UDF individual
    udf_define_source = CFD.DEFINE_SOURCE_calcocarbonic
    _named_individual(
        g, udf_define_source, CFD.Fix,
        "DEFINE_SOURCE calcocarbonic UDF",
        "Fluent UDF implementing calcocarbonic equilibrium source terms for CO₂, Ca²⁺, HCO₃⁻ "
        "in DEFINE_SOURCE macro. Must use I_AM_NODE_ZERO guard for parallel safety.",
    )
    g.add((CFD.CO2_dissolution, CFD.requires_parameter, udf_define_source))

    # Porous media BCs
    inlet_bc = CFD.limestone_inlet_velocity
    _named_individual(
        g, inlet_bc, CFD.InletBC,
        "Limestone Inlet Velocity",
        "Uniform velocity inlet with CO₂ species mass fraction at the bottom of the packed column.",
    )
    outlet_bc = CFD.limestone_outlet_pressure
    _named_individual(
        g, outlet_bc, CFD.OutletBC,
        "Limestone Outlet Pressure",
        "Pressure outlet at the top of the packed column with backflow suppression for species.",
    )
    g.add((CFD.LimestoneContactorCase, CFD.has_boundary_condition, inlet_bc))
    g.add((CFD.LimestoneContactorCase, CFD.has_boundary_condition, outlet_bc))


# ── Scenario 3: Solver comparison triples ───────────────────────────────────

def _add_solver_comparisons(g: Graph) -> None:
    """Add comparative relationships between solvers for the agent to reason over."""

    # pimpleFoam vs interFoam for multiphase
    interfoam_note = CFD.note_interfoam_multiphase
    g.add((interfoam_note, RDF.type, OWL.NamedIndividual))
    g.add((interfoam_note, RDF.type, CFD.Fix))
    g.add((interfoam_note, RDFS.label, Literal("Use interFoam for free-surface VOF")))
    g.add((interfoam_note, RDFS.comment, Literal(
        "pimpleFoam does not solve phase fraction — use interFoam (or compressibleInterFoam) "
        "for two-fluid free-surface problems. pimpleFoam handles single-phase transient RANS."
    )))

    # simpleFoam can diverge if URF too high
    urf_divergence = CFD.HighURF_Divergence
    _named_individual(
        g, urf_divergence, CFD.DivergenceError,
        "High URF Divergence",
        "simpleFoam SIMPLE algorithm diverges when under-relaxation factors for U or p are "
        "set above ~0.8. Typical stable values: URF_U=0.7, URF_p=0.3.",
    )
    g.add((CFD.simpleFoam, CFD.may_cause_error, urf_divergence))
    g.add((urf_divergence, CFD.is_fixed_by, CFD.ReduceURF))


# ── Main ─────────────────────────────────────────────────────────────────────

def populate(input_path: Path = ONTOLOGY_IN, output_path: Path = ONTOLOGY_OUT) -> Graph:
    """Load, enrich, and return the populated RDF graph.

    Args:
        input_path: Path to the base ontology TTL file.
        output_path: Path where the enriched TTL is saved.

    Returns:
        The populated rdflib Graph.
    """
    print(f"Loading base ontology from {input_path} …")
    g = _load_base(input_path)
    print(f"  Triples before population: {len(g)}")

    _add_dambreak_scenario(g)
    _add_limestone_scenario(g)
    _add_solver_comparisons(g)

    print(f"  Triples after population:  {len(g)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(str(output_path), format="turtle")
    print(f"Saved populated ontology → {output_path}")
    return g


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Populate the CFD ontology with scenario-specific triples."
    )
    parser.add_argument(
        "--input",
        default=str(ONTOLOGY_IN),
        help=f"Path to base TTL file (default: {ONTOLOGY_IN})",
    )
    parser.add_argument(
        "--output",
        default=str(ONTOLOGY_OUT),
        help=f"Output path for enriched TTL (default: {ONTOLOGY_OUT})",
    )
    args = parser.parse_args()
    populate(Path(args.input), Path(args.output))


if __name__ == "__main__":
    _cli()
