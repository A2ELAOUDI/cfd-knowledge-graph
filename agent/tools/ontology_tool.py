"""LangChain tools for ontology introspection and class hierarchy queries.

These tools expose the OWL2 class hierarchy, property definitions, and
individual metadata to the KG agent — without executing arbitrary SPARQL.
They serve as "schema-aware" tools that help the LLM understand what
identifiers to use when calling the SPARQL tools.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.tools import tool
from rdflib import Graph, Namespace, RDF, RDFS, OWL, URIRef

CFD = Namespace("http://cfd-ontology.org/cfd#")

REPO_ROOT = Path(__file__).parent.parent.parent
DEFAULT_TTL = REPO_ROOT / "ontology" / "cfd_ontology.ttl"

_graph: Graph | None = None


def _get_graph() -> Graph:
    global _graph
    if _graph is None:
        _graph = Graph()
        _graph.parse(str(DEFAULT_TTL), format="turtle")
        _graph.bind("cfd", CFD)
    return _graph


def _local(uri: URIRef) -> str:
    s = str(uri)
    return s.split("#")[-1] if "#" in s else s.split("/")[-1]


def _label(g: Graph, uri: URIRef) -> str:
    for _, _, o in g.triples((uri, RDFS.label, None)):
        return str(o)
    return _local(uri)


# ── Tool: list all classes ────────────────────────────────────────────────────


@tool
def ontology_list_classes() -> str:
    """List all OWL classes defined in the CFD ontology with their subclass relationships.

    Returns:
        A formatted string showing the full class hierarchy of the CFD ontology.
    """
    g = _get_graph()

    # Gather all classes
    classes: dict[str, set[str]] = {}  # child → set of parents
    for s, _, o in g.triples((None, RDFS.subClassOf, None)):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            child = _local(s)
            parent = _local(o)
            if "cfd-ontology" in str(s):
                classes.setdefault(child, set()).add(parent)

    # Find roots (no CFD parent)
    roots = [c for c, parents in classes.items() if not any(
        "cfd-ontology" in p for p in parents
    )]
    # Also include classes with no entry yet
    for s, _, _ in g.triples((None, RDF.type, OWL.Class)):
        if isinstance(s, URIRef) and "cfd-ontology" in str(s):
            lc = _local(s)
            if lc not in classes:
                roots.append(lc)
                classes[lc] = set()

    roots = sorted(set(roots))
    children: dict[str, list[str]] = {}
    for child, parents in classes.items():
        for p in parents:
            if "cfd-ontology" in p or p in roots:
                children.setdefault(p, []).append(child)

    def _render(cls: str, indent: int = 0) -> list[str]:
        lines = [" " * indent + f"- {cls}"]
        for child in sorted(children.get(cls, [])):
            lines.extend(_render(child, indent + 2))
        return lines

    output = ["**CFD Ontology — Class Hierarchy**", ""]
    for root in roots:
        output.extend(_render(root))
    return "\n".join(output)


# ── Tool: list all individuals of a class ────────────────────────────────────


@tool
def ontology_list_individuals(class_name: str) -> str:
    """List all named individuals of a given OWL class in the CFD ontology.

    Args:
        class_name: Local name of the OWL class, e.g. 'Solver', 'Error', 'Fix',
                    'NumericalScheme', 'PhysicalPhenomenon'.

    Returns:
        A formatted string listing all individuals of the requested class.
    """
    g = _get_graph()

    class_uri = CFD[class_name]

    # Collect individuals of the class and its subclasses
    subclasses = {class_uri}
    for s, _, _ in g.triples((None, RDFS.subClassOf, class_uri)):
        subclasses.add(s)  # type: ignore[arg-type]
    # Recurse one more level
    for sc in list(subclasses):
        for s, _, _ in g.triples((None, RDFS.subClassOf, sc)):
            subclasses.add(s)  # type: ignore[arg-type]

    individuals = []
    for sc in subclasses:
        for ind, _, _ in g.triples((None, RDF.type, sc)):
            if isinstance(ind, URIRef) and "cfd-ontology" in str(ind):
                lab = _label(g, ind)
                # Get comment
                comment = ""
                for _, _, o in g.triples((ind, RDFS.comment, None)):
                    comment = str(o)[:120] + ("…" if len(str(o)) > 120 else "")
                    break
                individuals.append((lab, _local(ind), comment))

    individuals = sorted(set(individuals))

    if not individuals:
        return (
            f"No individuals found for class '{class_name}'. "
            f"Available classes include: Solver, Error, Fix, NumericalScheme, "
            f"PhysicalPhenomenon, BoundaryCondition, CFDSimulation, Parameter."
        )

    lines = [f"**{class_name}** individuals:", ""]
    for label, local_name, comment in individuals:
        lines.append(f"- `{local_name}` — {label}")
        if comment:
            lines.append(f"  *{comment}*")
    return "\n".join(lines)


# ── Tool: describe an individual ─────────────────────────────────────────────


@tool
def ontology_describe_individual(individual_name: str) -> str:
    """Return all triples (properties and values) for a named individual in the CFD ontology.

    Useful for inspecting all known facts about a solver, error, fix, or other entity
    before formulating a SPARQL query.

    Args:
        individual_name: Local name of the individual, e.g. 'interFoam', 'SpeciesPlateau',
                         'ReduceMaxCo', 'DarcyForchheimer'.

    Returns:
        A formatted description of all outgoing triples for the individual.
    """
    g = _get_graph()
    uri = CFD[individual_name]

    lines = [f"**{individual_name}** — knowledge graph facts:", ""]

    found_any = False
    skip_props = {str(RDF.type), str(OWL.NamedIndividual)}

    for _, p, o in g.triples((uri, None, None)):
        prop = _local(p)  # type: ignore[arg-type]
        if str(p) in skip_props:
            continue
        if isinstance(o, URIRef):
            val = _local(o)
        else:
            val = str(o)
        lines.append(f"- **{prop}**: {val}")
        found_any = True

    # Types
    types = []
    for _, _, t in g.triples((uri, RDF.type, None)):
        if str(t) != str(OWL.NamedIndividual):
            types.append(_local(t))  # type: ignore[arg-type]
    if types:
        lines.insert(2, f"- **rdf:type**: {', '.join(sorted(types))}")
        found_any = True

    if not found_any:
        return (
            f"No information found for individual '{individual_name}'. "
            f"Use `ontology_list_individuals` to discover available identifiers."
        )

    return "\n".join(lines)


# ── Tool: list object properties ─────────────────────────────────────────────


@tool
def ontology_list_properties() -> str:
    """List all object and data properties defined in the CFD ontology.

    Returns the property name, domain class, range class, and a short description.
    Useful for understanding what SPARQL query patterns are valid.

    Returns:
        A formatted table of all ontology properties.
    """
    g = _get_graph()

    lines = ["**CFD Ontology — Properties**", ""]

    # Object properties
    lines.append("### Object Properties")
    lines.append("")
    for prop, _, _ in g.triples((None, RDF.type, OWL.ObjectProperty)):
        if not isinstance(prop, URIRef) or "cfd-ontology" not in str(prop):
            continue
        prop_name = _local(prop)
        domains = [_local(o) for _, _, o in g.triples((prop, RDFS.domain, None))]  # type: ignore
        ranges = [_local(o) for _, _, o in g.triples((prop, RDFS.range, None))]  # type: ignore
        comment = ""
        for _, _, o in g.triples((prop, RDFS.comment, None)):
            comment = str(o)
            break
        domain_str = ", ".join(domains) if domains else "any"
        range_str = ", ".join(ranges) if ranges else "any"
        lines.append(f"- **`{prop_name}`** ({domain_str} → {range_str}): {comment}")

    lines.append("")
    lines.append("### Data Properties")
    lines.append("")
    for prop, _, _ in g.triples((None, RDF.type, OWL.DatatypeProperty)):
        if not isinstance(prop, URIRef) or "cfd-ontology" not in str(prop):
            continue
        prop_name = _local(prop)
        domains = [_local(o) for _, _, o in g.triples((prop, RDFS.domain, None))]  # type: ignore
        ranges = [str(o).split("#")[-1] for _, _, o in g.triples((prop, RDFS.range, None))]
        comment = ""
        for _, _, o in g.triples((prop, RDFS.comment, None)):
            comment = str(o)
            break
        domain_str = ", ".join(domains) if domains else "any"
        range_str = ", ".join(ranges) if ranges else "any"
        lines.append(f"- **`{prop_name}`** ({domain_str} → {range_str}): {comment}")

    return "\n".join(lines)


# ── Exported tool list ────────────────────────────────────────────────────────

ONTOLOGY_TOOLS = [
    ontology_list_classes,
    ontology_list_individuals,
    ontology_describe_individual,
    ontology_list_properties,
]
