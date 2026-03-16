"""SPARQL query functions for the CFD ontology.

All functions load the ontology into an rdflib Graph and execute SPARQL
SELECT queries. Results are returned as lists of dictionaries for easy
consumption by the LangGraph agent tools.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rdflib import Graph, Namespace, URIRef
from rdflib.plugins.sparql import prepareQuery

# ── Ontology path ────────────────────────────────────────────────────────────

_ONTOLOGY_PATH = Path(__file__).parent.parent / "ontology" / "cfd_ontology.ttl"

# ── Namespace ────────────────────────────────────────────────────────────────

CFD = Namespace("http://cfd-ontology.org/cfd#")

# ── Prefix string injected into every query ──────────────────────────────────

_PREFIXES = """
PREFIX cfd:  <http://cfd-ontology.org/cfd#>
PREFIX owl:  <http://www.w3.org/2002/07/owl#>
PREFIX rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX xsd:  <http://www.w3.org/2001/XMLSchema#>
"""


# ── Graph loader (cached per session) ────────────────────────────────────────

_graph: Graph | None = None


def _get_graph(ontology_path: str | Path | None = None) -> Graph:
    """Load and cache the ontology graph.

    Args:
        ontology_path: Override path to the .ttl file. Defaults to
                       ``ontology/cfd_ontology.ttl`` relative to the repo root.

    Returns:
        An rdflib Graph with the ontology parsed.
    """
    global _graph
    if _graph is None:
        path = Path(ontology_path) if ontology_path else _ONTOLOGY_PATH
        _graph = Graph()
        _graph.parse(str(path), format="turtle")
        _graph.bind("cfd", CFD)
    return _graph


def _reset_graph() -> None:
    """Force the next call to _get_graph() to reload from disk (useful in tests)."""
    global _graph
    _graph = None


def _uri_to_local(uri: Any) -> str:
    """Extract the local name from a URIRef or return the string as-is."""
    if isinstance(uri, URIRef):
        frag = str(uri).split("#")[-1]
        return frag if frag else str(uri)
    return str(uri)


def _rows_to_dicts(results) -> list[dict[str, str]]:
    """Convert rdflib query result rows to plain dicts with local names."""
    out = []
    for row in results:
        d = {}
        for var in results.vars:
            val = getattr(row, str(var), None)
            d[str(var)] = _uri_to_local(val) if val is not None else ""
        out.append(d)
    return out


# ── Query 1: Find solvers recommended for a phenomenon ───────────────────────

def find_solver_for_phenomenon(
    phenomenon: str,
    ontology_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return all solvers recommended for a given physical phenomenon.

    Args:
        phenomenon: Local name of the phenomenon individual, e.g.
                    ``"VOF_multiphase"`` or ``"RANS_turbulence"``.
        ontology_path: Optional override for the ontology TTL file path.

    Returns:
        List of dicts with keys ``solver``, ``label``, ``comment``.

    Example::

        >>> find_solver_for_phenomenon("VOF_multiphase")
        [{'solver': 'interFoam', 'label': 'interFoam', 'comment': '...'}]
    """
    g = _get_graph(ontology_path)
    query = (
        _PREFIXES
        + f"""
    SELECT ?solver ?label ?comment WHERE {{
        ?solver cfd:recommended_for cfd:{phenomenon} .
        OPTIONAL {{ ?solver rdfs:label ?label . }}
        OPTIONAL {{ ?solver rdfs:comment ?comment . }}
    }}
    ORDER BY ?label
    """
    )
    results = g.query(query)
    return _rows_to_dicts(results)


# ── Query 2: Find common errors for a solver ─────────────────────────────────

def find_common_errors_for_solver(
    solver: str,
    ontology_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return all errors that a given solver may cause.

    Args:
        solver: Local name of the solver individual, e.g. ``"interFoam"``.
        ontology_path: Optional override for the ontology TTL file path.

    Returns:
        List of dicts with keys ``error``, ``label``, ``comment``,
        ``residual_threshold``.

    Example::

        >>> find_common_errors_for_solver("interFoam")
        [{'error': 'FPE_divergence', ...}, {'error': 'HighCourantNumber', ...}]
    """
    g = _get_graph(ontology_path)
    query = (
        _PREFIXES
        + f"""
    SELECT ?error ?label ?comment ?threshold WHERE {{
        cfd:{solver} cfd:may_cause_error ?error .
        OPTIONAL {{ ?error rdfs:label ?label . }}
        OPTIONAL {{ ?error rdfs:comment ?comment . }}
        OPTIONAL {{ ?error cfd:residual_threshold ?threshold . }}
    }}
    ORDER BY ?label
    """
    )
    results = g.query(query)
    return _rows_to_dicts(results)


# ── Query 3: Get fixes for an error type ─────────────────────────────────────

def get_fix_for_error(
    error_type: str,
    ontology_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return all fixes for a given error type.

    Traverses ``cfd:is_fixed_by`` from the named error individual.

    Args:
        error_type: Local name of the error individual, e.g.
                    ``"FPE_divergence"`` or ``"SpeciesPlateau"``.
        ontology_path: Optional override for the ontology TTL file path.

    Returns:
        List of dicts with keys ``fix``, ``label``, ``comment``.

    Example::

        >>> get_fix_for_error("SpeciesPlateau")
        [{'fix': 'ImproveSpeciesCoupling', ...}, {'fix': 'ReduceURF', ...}]
    """
    g = _get_graph(ontology_path)
    query = (
        _PREFIXES
        + f"""
    SELECT ?fix ?label ?comment WHERE {{
        cfd:{error_type} cfd:is_fixed_by ?fix .
        OPTIONAL {{ ?fix rdfs:label ?label . }}
        OPTIONAL {{ ?fix rdfs:comment ?comment . }}
    }}
    ORDER BY ?label
    """
    )
    results = g.query(query)
    return _rows_to_dicts(results)


# ── Query 4: Recommend schemes for a case type / phenomenon ──────────────────

def recommend_schemes_for_case(
    phenomenon: str,
    ontology_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return numerical schemes appropriate for a given physical phenomenon.

    Args:
        phenomenon: Local name of the phenomenon individual, e.g.
                    ``"MultiphaseFlow"`` or ``"RANS_turbulence"``.
        ontology_path: Optional override for the ontology TTL file path.

    Returns:
        List of dicts with keys ``scheme``, ``label``, ``comment``,
        ``scheme_type``.

    Example::

        >>> recommend_schemes_for_case("MultiphaseFlow")
        [{'scheme': 'Euler_ddt', ...}, {'scheme': 'GaussLimitedLinear', ...}, ...]
    """
    g = _get_graph(ontology_path)
    # Also match subclass individuals using rdfs:subClassOf reasoning
    query = (
        _PREFIXES
        + f"""
    SELECT DISTINCT ?scheme ?label ?comment ?scheme_type WHERE {{
        ?scheme cfd:appropriate_for ?phenom .
        ?phenom (rdf:type|rdfs:subClassOf)* cfd:{phenomenon} .
        OPTIONAL {{ ?scheme rdfs:label ?label . }}
        OPTIONAL {{ ?scheme rdfs:comment ?comment . }}
        OPTIONAL {{ ?scheme rdf:type ?scheme_type .
                    FILTER(?scheme_type != owl:NamedIndividual)
                    FILTER(STRSTARTS(STR(?scheme_type), "http://cfd-ontology.org/cfd#")) }}
    }}
    ORDER BY ?scheme_type ?label
    """
    )
    results = g.query(query)
    return _rows_to_dicts(results)


# ── Query 5: Get parameters for porous media ─────────────────────────────────

def get_parameters_for_porous_media(
    ontology_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return all parameters required by the Darcy-Forchheimer porous media model.

    Args:
        ontology_path: Optional override for the ontology TTL file path.

    Returns:
        List of dicts with keys ``param``, ``param_name``, ``param_value``,
        ``label``.

    Example::

        >>> get_parameters_for_porous_media()
        [{'param': 'param_porosity', 'param_name': 'porosity', ...}, ...]
    """
    g = _get_graph(ontology_path)
    query = (
        _PREFIXES
        + """
    SELECT ?param ?param_name ?param_value ?label WHERE {
        cfd:DarcyForchheimer cfd:requires_parameter ?param .
        OPTIONAL { ?param cfd:parameter_name ?param_name . }
        OPTIONAL { ?param cfd:parameter_value ?param_value . }
        OPTIONAL { ?param rdfs:label ?label . }
    }
    ORDER BY ?param_name
    """
    )
    results = g.query(query)
    return _rows_to_dicts(results)


# ── Bonus Query: Full error → fix chain for a solver ─────────────────────────

def get_error_fix_chain_for_solver(
    solver: str,
    ontology_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Return the complete error → fix chain for a solver in one SPARQL query.

    Useful for generating a full diagnostic report in the LangGraph agent.

    Args:
        solver: Local name of the solver individual, e.g. ``"interFoam"``.
        ontology_path: Optional override for the ontology TTL file path.

    Returns:
        List of dicts with keys ``error``, ``error_label``, ``fix``,
        ``fix_label``, ``threshold``.

    Example::

        >>> get_error_fix_chain_for_solver("interFoam")
        [{'error': 'FPE_divergence', 'fix': 'ReduceMaxCo', ...}, ...]
    """
    g = _get_graph(ontology_path)
    query = (
        _PREFIXES
        + f"""
    SELECT ?error ?error_label ?fix ?fix_label ?threshold WHERE {{
        cfd:{solver} cfd:may_cause_error ?error .
        ?error cfd:is_fixed_by ?fix .
        OPTIONAL {{ ?error rdfs:label ?error_label . }}
        OPTIONAL {{ ?fix rdfs:label ?fix_label . }}
        OPTIONAL {{ ?error cfd:residual_threshold ?threshold . }}
    }}
    ORDER BY ?error_label ?fix_label
    """
    )
    results = g.query(query)
    return _rows_to_dicts(results)


# ── Bonus Query: All class individuals summary ────────────────────────────────

def list_all_solvers(ontology_path: str | Path | None = None) -> list[dict[str, str]]:
    """Return all named solver individuals with their labels and types."""
    g = _get_graph(ontology_path)
    query = (
        _PREFIXES
        + """
    SELECT ?solver ?label ?type WHERE {
        ?solver rdf:type ?type .
        ?type rdfs:subClassOf* cfd:Solver .
        FILTER(?type != owl:NamedIndividual)
        OPTIONAL { ?solver rdfs:label ?label . }
    }
    ORDER BY ?type ?label
    """
    )
    results = g.query(query)
    return _rows_to_dicts(results)


def list_all_errors(ontology_path: str | Path | None = None) -> list[dict[str, str]]:
    """Return all named error individuals with their labels and thresholds."""
    g = _get_graph(ontology_path)
    query = (
        _PREFIXES
        + """
    SELECT ?error ?label ?threshold WHERE {
        ?error rdf:type ?type .
        ?type rdfs:subClassOf* cfd:Error .
        FILTER(?type != owl:NamedIndividual)
        OPTIONAL { ?error rdfs:label ?label . }
        OPTIONAL { ?error cfd:residual_threshold ?threshold . }
    }
    ORDER BY ?label
    """
    )
    results = g.query(query)
    return _rows_to_dicts(results)
