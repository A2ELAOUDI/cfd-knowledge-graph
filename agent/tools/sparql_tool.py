"""LangChain tools wrapping the SPARQL query functions for the KG agent.

Each tool is decorated with ``@tool`` so it can be bound to a LangGraph
``ToolNode``. The tools call the functions in ``knowledge_graph.sparql_queries``
and format the results as human-readable text for the LLM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

from knowledge_graph.sparql_queries import (
    find_solver_for_phenomenon,
    find_common_errors_for_solver,
    get_fix_for_error,
    recommend_schemes_for_case,
    get_parameters_for_porous_media,
    get_error_fix_chain_for_solver,
    list_all_solvers,
    list_all_errors,
    _reset_graph,
)

# ── Tool: find solver for phenomenon ─────────────────────────────────────────


@tool
def sparql_solver_for_phenomenon(phenomenon: str) -> str:
    """Query the CFD knowledge graph to find solvers recommended for a physical phenomenon.

    Args:
        phenomenon: The local name of the phenomenon individual in the ontology.
                    Examples: 'VOF_multiphase', 'RANS_turbulence', 'SpeciesTransport',
                    'PorousMedia', 'ChemicalReaction', 'HeatTransfer'.

    Returns:
        A formatted string listing recommended solvers with descriptions.
    """
    rows = find_solver_for_phenomenon(phenomenon)
    if not rows:
        return (
            f"No solvers found in the knowledge graph for phenomenon '{phenomenon}'. "
            f"Try one of: VOF_multiphase, RANS_turbulence, SpeciesTransport, PorousMedia, "
            f"ChemicalReaction, HeatTransfer."
        )

    lines = [f"Solvers recommended for **{phenomenon}**:"]
    for r in rows:
        label = r.get("label") or r.get("solver", "?")
        comment = r.get("comment", "")
        lines.append(f"- **{label}**: {comment}")
    return "\n".join(lines)


# ── Tool: find errors for solver ─────────────────────────────────────────────


@tool
def sparql_errors_for_solver(solver: str) -> str:
    """Query the CFD knowledge graph for known errors associated with a solver.

    Args:
        solver: The local name of the solver individual in the ontology.
                Examples: 'interFoam', 'simpleFoam', 'pimpleFoam', 'rhoPimpleFoam',
                'fluent_species_solver'.

    Returns:
        A formatted string listing potential errors and their residual thresholds.
    """
    rows = find_common_errors_for_solver(solver)
    if not rows:
        return (
            f"No known errors found for solver '{solver}'. "
            f"Valid solvers include: interFoam, simpleFoam, pimpleFoam, rhoPimpleFoam, "
            f"fluent_species_solver."
        )

    lines = [f"Known errors for **{solver}**:"]
    for r in rows:
        label = r.get("label") or r.get("error", "?")
        comment = r.get("comment", "")
        threshold = r.get("threshold", "")
        threshold_str = f" (residual threshold: {threshold})" if threshold else ""
        lines.append(f"- **{label}**{threshold_str}: {comment}")
    return "\n".join(lines)


# ── Tool: get fixes for an error ─────────────────────────────────────────────


@tool
def sparql_fixes_for_error(error_type: str) -> str:
    """Query the CFD knowledge graph for fixes that resolve a convergence or stability error.

    Args:
        error_type: The local name of the error individual in the ontology.
                    Examples: 'FPE_divergence', 'HighCourantNumber', 'PressureOscillation',
                    'SpeciesPlateau', 'MeshSkewness'.

    Returns:
        A formatted string listing actionable fixes with descriptions.
    """
    rows = get_fix_for_error(error_type)
    if not rows:
        return (
            f"No fixes found in the knowledge graph for error '{error_type}'. "
            f"Valid errors include: FPE_divergence, HighCourantNumber, PressureOscillation, "
            f"SpeciesPlateau, MeshSkewness."
        )

    lines = [f"Fixes for **{error_type}**:"]
    for r in rows:
        fix_id = r.get("fix", "")
        label = r.get("label") or r.get("fix", "?")
        comment = r.get("comment", "")
        id_suffix = f" (`{fix_id}`)" if fix_id and fix_id != label else ""
        lines.append(f"- **{label}**{id_suffix}: {comment}")
    return "\n".join(lines)


# ── Tool: recommend schemes for a case type ──────────────────────────────────


@tool
def sparql_schemes_for_case(phenomenon: str) -> str:
    """Query the CFD knowledge graph for numerical schemes appropriate for a physical phenomenon.

    Args:
        phenomenon: The local name of the phenomenon class or individual.
                    Examples: 'MultiphaseFlow', 'RANS_turbulence', 'SpeciesTransport',
                    'VOF_multiphase'.

    Returns:
        A formatted string listing recommended schemes by type.
    """
    rows = recommend_schemes_for_case(phenomenon)
    if not rows:
        return (
            f"No schemes found for phenomenon '{phenomenon}'. "
            f"Try: MultiphaseFlow, RANS_turbulence, SpeciesTransport, VOF_multiphase."
        )

    lines = [f"Numerical schemes appropriate for **{phenomenon}**:"]
    by_type: dict[str, list[str]] = {}
    for r in rows:
        scheme_id = r.get("scheme", "")
        label = r.get("label") or r.get("scheme", "?")
        comment = r.get("comment", "")
        stype = r.get("scheme_type", "Other")
        id_suffix = f" (`{scheme_id}`)" if scheme_id and scheme_id != label else ""
        by_type.setdefault(stype, []).append(f"  - **{label}**{id_suffix}: {comment}")

    for stype, items in by_type.items():
        lines.append(f"\n*{stype}*:")
        lines.extend(items)
    return "\n".join(lines)


# ── Tool: porous media parameters ────────────────────────────────────────────


@tool
def sparql_porous_media_parameters() -> str:
    """Query the CFD knowledge graph for parameters required by the Darcy-Forchheimer porous media model.

    Returns:
        A formatted string listing all required porous media parameters with typical values.
    """
    rows = get_parameters_for_porous_media()
    if not rows:
        return "No porous media parameters found in the knowledge graph."

    lines = ["**Darcy-Forchheimer porous media parameters**:", ""]
    for r in rows:
        name = r.get("param_name") or r.get("param", "?")
        value = r.get("param_value", "")
        label = r.get("label", "")
        lines.append(f"- `{name}` ({label}): {value}")

    lines += [
        "",
        "Equation: ∇p = μ·**D**·U + ½ρ·**F**·|U|·U",
        "where **D** is the viscous resistance tensor [1/m²] and **F** is the inertial resistance tensor [1/m].",
    ]
    return "\n".join(lines)


# ── Tool: full error-fix chain for solver ─────────────────────────────────────


@tool
def sparql_error_fix_chain(solver: str) -> str:
    """Query the CFD knowledge graph for the complete error → fix diagnostic chain for a solver.

    Performs a multi-hop SPARQL query: solver → may_cause_error → error → is_fixed_by → fix.
    Useful for generating a full pre-simulation checklist or post-divergence diagnostic.

    Args:
        solver: The local name of the solver individual in the ontology.
                Examples: 'interFoam', 'simpleFoam', 'fluent_species_solver'.

    Returns:
        A formatted diagnostic table linking each error to its recommended fixes.
    """
    rows = get_error_fix_chain_for_solver(solver)
    if not rows:
        return f"No error-fix chain found for solver '{solver}'."

    lines = [f"**{solver}** — error → fix diagnostic chain:", ""]
    current_error = None
    for r in rows:
        error_label = r.get("error_label") or r.get("error", "?")
        fix_label = r.get("fix_label") or r.get("fix", "?")
        threshold = r.get("threshold", "")

        if error_label != current_error:
            threshold_str = f" [threshold: {threshold}]" if threshold else ""
            lines.append(f"**{error_label}**{threshold_str}")
            current_error = error_label

        lines.append(f"  → Fix: {fix_label}")

    return "\n".join(lines)


# ── Tool: ontology overview ───────────────────────────────────────────────────


@tool
def sparql_list_all_solvers() -> str:
    """List all solver individuals in the CFD knowledge graph with their types.

    Returns:
        A formatted string listing all known CFD solvers.
    """
    rows = list_all_solvers()
    if not rows:
        return "No solvers found in the knowledge graph."

    lines = ["**Available CFD solvers in the knowledge graph**:", ""]
    by_type: dict[str, list[str]] = {}
    for r in rows:
        label = r.get("label") or r.get("solver", "?")
        stype = r.get("type", "Solver")
        by_type.setdefault(stype, []).append(label)

    for stype, items in sorted(by_type.items()):
        lines.append(f"*{stype}*: {', '.join(items)}")
    return "\n".join(lines)


# ── Exported tool list ────────────────────────────────────────────────────────

SPARQL_TOOLS = [
    sparql_solver_for_phenomenon,
    sparql_errors_for_solver,
    sparql_fixes_for_error,
    sparql_schemes_for_case,
    sparql_porous_media_parameters,
    sparql_error_fix_chain,
    sparql_list_all_solvers,
]
