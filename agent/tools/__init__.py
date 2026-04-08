"""KG agent tools: SPARQL queries and ontology introspection."""

from agent.tools.sparql_tool import SPARQL_TOOLS
from agent.tools.ontology_tool import ONTOLOGY_TOOLS

ALL_TOOLS = SPARQL_TOOLS + ONTOLOGY_TOOLS

__all__ = ["SPARQL_TOOLS", "ONTOLOGY_TOOLS", "ALL_TOOLS"]
