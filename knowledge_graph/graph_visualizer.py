"""Visualise the CFD knowledge graph.

Two outputs are generated:
- An interactive HTML file (``cfd_kg.html``) using pyvis
- A static PNG (``cfd_kg.png``) using NetworkX + matplotlib

Run from the repo root::

    python -m knowledge_graph.graph_visualizer
    python -m knowledge_graph.graph_visualizer --output-dir reports/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdflib import Graph, Namespace, RDF, RDFS, OWL, URIRef

# ── Optional imports ─────────────────────────────────────────────────────────

try:
    import networkx as nx
    _HAS_NX = True
except ImportError:  # pragma: no cover
    _HAS_NX = False

try:
    from pyvis.network import Network
    _HAS_PYVIS = True
except ImportError:  # pragma: no cover
    _HAS_PYVIS = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    _HAS_MPL = True
except ImportError:  # pragma: no cover
    _HAS_MPL = False

# ── Namespace ────────────────────────────────────────────────────────────────

CFD = Namespace("http://cfd-ontology.org/cfd#")

REPO_ROOT = Path(__file__).parent.parent
DEFAULT_TTL = REPO_ROOT / "ontology" / "cfd_ontology.ttl"

# ── Node colour map (by class type) ─────────────────────────────────────────

_CLASS_COLOURS = {
    "Solver": "#4e79a7",
    "MultiphaseSolver": "#76b7b2",
    "SteadySolver": "#59a14f",
    "TransientSolver": "#f28e2b",
    "CompressibleSolver": "#e15759",
    "PhysicalPhenomenon": "#edc948",
    "NumericalScheme": "#b07aa1",
    "Error": "#ff9da7",
    "Fix": "#9c755f",
    "BoundaryCondition": "#bab0ac",
    "CFDSimulation": "#76b7b2",
    "Parameter": "#d37295",
    "PhysicalDomain": "#af7aa1",
    "default": "#aaaaaa",
}


def _local(uri: URIRef) -> str:
    """Extract the local fragment from a URI."""
    s = str(uri)
    return s.split("#")[-1] if "#" in s else s.split("/")[-1]


def _get_individual_type(g: Graph, individual: URIRef) -> str:
    """Return the most-specific class name for an individual."""
    priority = [
        "MultiphaseSolver", "SteadySolver", "TransientSolver", "CompressibleSolver",
        "MultiphaseFlow", "Turbulence", "SpeciesTransport", "PorousMedia", "ChemicalReaction",
        "HeatTransfer", "DivergenceError", "OscillationError", "MeshQualityError",
        "ConvergencePlateau", "CourantNumberViolation",
        "Solver", "PhysicalPhenomenon", "NumericalScheme", "Error", "Fix",
        "BoundaryCondition", "OpenFOAMCase", "FluentCase", "CFDSimulation",
        "Parameter", "PhysicalDomain",
    ]
    types_found = set()
    for _, _, t in g.triples((individual, RDF.type, None)):
        loc = _local(t)
        if loc not in ("NamedIndividual",):
            types_found.add(loc)

    for cls in priority:
        if cls in types_found:
            return cls
    return next(iter(types_found)) if types_found else "default"


# ── Build NetworkX graph ─────────────────────────────────────────────────────

_OBJECT_PROPS = {
    str(CFD.recommended_for): "recommended_for",
    str(CFD.may_cause_error): "may_cause_error",
    str(CFD.is_fixed_by): "is_fixed_by",
    str(CFD.appropriate_for): "appropriate_for",
    str(CFD.models_phenomenon): "models_phenomenon",
    str(CFD.uses_solver): "uses_solver",
    str(CFD.requires_parameter): "requires_parameter",
}


def build_nx_graph(ttl_path: Path = DEFAULT_TTL) -> "nx.DiGraph":
    """Build a NetworkX DiGraph from the ontology.

    Only named individuals and the key object properties are included
    (class hierarchy triples are excluded to keep the graph readable).
    """
    if not _HAS_NX:
        raise ImportError("networkx is required: pip install networkx")

    g = Graph()
    g.parse(str(ttl_path), format="turtle")

    # Collect all named individuals
    individuals: set[URIRef] = set()
    for s, _, _ in g.triples((None, RDF.type, OWL.NamedIndividual)):
        individuals.add(s)  # type: ignore[arg-type]

    # Build DiGraph
    DG = nx.DiGraph()

    # Add nodes
    for ind in individuals:
        label = _local(ind)
        ind_type = _get_individual_type(g, ind)
        colour = _CLASS_COLOURS.get(ind_type, _CLASS_COLOURS["default"])
        DG.add_node(label, colour=colour, ind_type=ind_type, uri=str(ind))

    # Add edges for key object properties
    for prop_uri, prop_name in _OBJECT_PROPS.items():
        for s, p, o in g.triples((None, URIRef(prop_uri), None)):
            if isinstance(o, URIRef):
                s_label = _local(s)
                o_label = _local(o)
                if s_label in DG.nodes and o_label in DG.nodes:
                    DG.add_edge(s_label, o_label, label=prop_name)

    return DG


# ── pyvis interactive HTML ───────────────────────────────────────────────────

def export_interactive_html(
    ttl_path: Path = DEFAULT_TTL,
    output_path: Path = Path("cfd_kg.html"),
) -> None:
    """Generate an interactive HTML knowledge graph with pyvis.

    Args:
        ttl_path: Path to the Turtle ontology file.
        output_path: Destination for the generated HTML file.
    """
    if not _HAS_PYVIS:
        raise ImportError("pyvis is required: pip install pyvis")
    if not _HAS_NX:
        raise ImportError("networkx is required: pip install networkx")

    DG = build_nx_graph(ttl_path)

    net = Network(
        height="750px",
        width="100%",
        bgcolor="#1a1a2e",
        font_color="white",
        directed=True,
        notebook=False,
    )

    # Configure physics
    net.set_options(json.dumps({
        "physics": {
            "enabled": True,
            "barnesHut": {
                "gravitationalConstant": -4000,
                "centralGravity": 0.3,
                "springLength": 120,
                "springConstant": 0.04,
            }
        },
        "edges": {
            "arrows": {"to": {"enabled": True, "scaleFactor": 0.8}},
            "font": {"size": 10, "color": "#cccccc"},
            "color": {"color": "#888888"},
            "smooth": {"type": "continuous"},
        },
        "nodes": {
            "shape": "dot",
            "size": 16,
            "font": {"size": 13, "color": "white"},
            "borderWidth": 2,
        },
        "interaction": {
            "hover": True,
            "tooltipDelay": 200,
        }
    }))

    for node, data in DG.nodes(data=True):
        colour = data.get("colour", "#aaaaaa")
        ind_type = data.get("ind_type", "")
        net.add_node(
            node,
            label=node,
            color=colour,
            title=f"<b>{node}</b><br>Type: {ind_type}",
        )

    for src, dst, data in DG.edges(data=True):
        prop = data.get("label", "")
        net.add_edge(src, dst, label=prop, title=prop)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_path))
    print(f"Interactive graph → {output_path}")


# ── matplotlib static PNG ────────────────────────────────────────────────────

def export_static_png(
    ttl_path: Path = DEFAULT_TTL,
    output_path: Path = Path("cfd_kg.png"),
    figsize: tuple[int, int] = (20, 14),
) -> None:
    """Generate a static PNG knowledge graph using NetworkX + matplotlib.

    Args:
        ttl_path: Path to the Turtle ontology file.
        output_path: Destination for the generated PNG file.
        figsize: Figure size in inches (width, height).
    """
    if not _HAS_NX:
        raise ImportError("networkx is required: pip install networkx")
    if not _HAS_MPL:
        raise ImportError("matplotlib is required: pip install matplotlib")

    DG = build_nx_graph(ttl_path)

    # Use a hierarchical / spring layout
    pos = nx.spring_layout(DG, k=2.5, iterations=80, seed=42)

    fig, ax = plt.subplots(figsize=figsize, facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    node_colours = [DG.nodes[n].get("colour", "#aaaaaa") for n in DG.nodes()]
    nx.draw_networkx_nodes(DG, pos, ax=ax, node_color=node_colours, node_size=600, alpha=0.9)
    nx.draw_networkx_labels(DG, pos, ax=ax, font_size=7, font_color="white")

    # Edge colours by property type
    _EDGE_COLOURS = {
        "recommended_for": "#59a14f",
        "may_cause_error": "#e15759",
        "is_fixed_by": "#4e79a7",
        "appropriate_for": "#b07aa1",
        "models_phenomenon": "#f28e2b",
        "uses_solver": "#76b7b2",
        "requires_parameter": "#d37295",
    }
    for prop, colour in _EDGE_COLOURS.items():
        edges = [(u, v) for u, v, d in DG.edges(data=True) if d.get("label") == prop]
        if edges:
            nx.draw_networkx_edges(
                DG, pos, edgelist=edges, ax=ax,
                edge_color=colour, arrows=True,
                arrowsize=12, width=1.2, alpha=0.7,
                connectionstyle="arc3,rad=0.08",
            )

    # Legend
    legend_handles = [
        mpatches.Patch(color=c, label=p.replace("_", " "))
        for p, c in _EDGE_COLOURS.items()
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        fontsize=9,
        framealpha=0.3,
        facecolor="#2a2a4e",
        labelcolor="white",
        title="Relationship",
        title_fontsize=10,
    )

    ax.set_title("CFD Simulation Knowledge Graph", color="white", fontsize=16, pad=16)
    ax.axis("off")
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output_path), dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close()
    print(f"Static graph -> {output_path}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def _cli() -> None:
    parser = argparse.ArgumentParser(description="Visualise the CFD knowledge graph.")
    parser.add_argument(
        "--ttl",
        default=str(DEFAULT_TTL),
        help="Path to the ontology TTL file.",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for output files (default: current directory).",
    )
    parser.add_argument(
        "--html-only",
        action="store_true",
        help="Generate only the interactive HTML (skip PNG).",
    )
    parser.add_argument(
        "--png-only",
        action="store_true",
        help="Generate only the static PNG (skip HTML).",
    )
    args = parser.parse_args()

    ttl = Path(args.ttl)
    out_dir = Path(args.output_dir)

    if not args.png_only:
        try:
            export_interactive_html(ttl, out_dir / "cfd_kg.html")
        except ImportError as exc:
            print(f"[WARN] Skipping HTML: {exc}")

    if not args.html_only:
        try:
            export_static_png(ttl, out_dir / "cfd_kg.png")
        except ImportError as exc:
            print(f"[WARN] Skipping PNG: {exc}")


if __name__ == "__main__":
    _cli()
