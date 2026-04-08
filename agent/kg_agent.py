"""LangGraph KG agent for CFD simulation analysis.

The agent accepts natural-language questions from CFD engineers and answers
them using structured SPARQL queries against the OWL2 knowledge graph. It is
more precise than a RAG-only approach because every recommendation is grounded
in typed ontological relationships rather than unstructured text similarity.

Architecture
------------
::

    User message
         │
         ▼
    ┌─────────────┐
    │  agent node │  ← LLM with tools bound
    └──────┬──────┘
           │ tool calls?
     yes ──┘── no → END
     │
     ▼
    ┌──────────────┐
    │  tools node  │  ← SPARQL + ontology tools
    └──────┬───────┘
           │
           └──► agent node (loop)

Usage
-----
::

    from agent.kg_agent import KGAssistant

    assistant = KGAssistant(backend="openai")
    print(assistant.chat("Which solver should I use for a VOF free-surface simulation?"))
    print(assistant.chat("My interFoam case diverged — what should I check?"))

CLI::

    python -m agent.kg_agent
    python -m agent.kg_agent --backend anthropic --question "What parameters does Darcy-Forchheimer need?"
"""

from __future__ import annotations

import argparse
import os
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

from agent.tools.sparql_tool import SPARQL_TOOLS
from agent.tools.ontology_tool import ONTOLOGY_TOOLS

load_dotenv()

# ── All tools available to the agent ─────────────────────────────────────────

TOOLS = SPARQL_TOOLS + ONTOLOGY_TOOLS

# ── System prompt ─────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are an expert CFD (Computational Fluid Dynamics) assistant with deep knowledge
of OpenFOAM and ANSYS Fluent. You have access to a structured OWL2 knowledge graph of the CFD domain
via SPARQL query tools.

## Your approach

1. **Always query the knowledge graph first** before answering — use the SPARQL tools to retrieve
   ontology-grounded facts. This ensures your recommendations are precise and typed.

2. **Use ontology tools** (`ontology_list_individuals`, `ontology_describe_individual`) to discover
   the correct identifier names before running SPARQL queries.

3. **Chain tools** when needed:
   - First check what solver is recommended → then check what errors it may cause → then get fixes.
   - Use `sparql_error_fix_chain` for a complete diagnostic in one step.

4. **Ground every recommendation** in a KG fact. Cite the specific ontology individuals you found
   (e.g., "According to the knowledge graph, `cfd:interFoam` has `cfd:recommended_for cfd:VOF_multiphase`").

5. **Be honest about limitations** — the knowledge graph is an educational prototype. For production
   simulations, always validate against official OpenFOAM/Fluent documentation.

## Available tool categories

- `sparql_solver_for_phenomenon` — find solvers for a physical phenomenon
- `sparql_errors_for_solver` — known failure modes for a solver
- `sparql_fixes_for_error` — corrective actions for an error type
- `sparql_schemes_for_case` — recommended numerical schemes
- `sparql_porous_media_parameters` — Darcy-Forchheimer parameters
- `sparql_error_fix_chain` — full error→fix diagnostic for a solver
- `sparql_list_all_solvers` — list all known solvers
- `ontology_list_classes` — show the full class hierarchy
- `ontology_list_individuals` — list all individuals of a class
- `ontology_describe_individual` — full fact sheet for any ontology entity
- `ontology_list_properties` — all object and data properties

Always prefer structured KG queries over general knowledge when a relevant tool exists."""


# ── Agent state ───────────────────────────────────────────────────────────────


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ── LLM factory ──────────────────────────────────────────────────────────────


def _get_llm(backend: str | None = None):
    """Return a bound LLM based on the selected backend.

    Priority: explicit ``backend`` arg → OPENAI_API_KEY env → ANTHROPIC_API_KEY env.
    """
    backend = backend or ("openai" if os.getenv("OPENAI_API_KEY") else "anthropic")

    if backend == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(TOOLS)
    elif backend == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-3-5-haiku-latest", temperature=0).bind_tools(TOOLS)
    else:
        raise ValueError(f"Unknown backend: {backend!r}. Choose 'openai' or 'anthropic'.")


# ── Graph construction ────────────────────────────────────────────────────────


def build_graph(backend: str | None = None):
    """Build and compile the LangGraph StateGraph.

    Args:
        backend: ``"openai"`` or ``"anthropic"``. Auto-detected from env if ``None``.

    Returns:
        A compiled LangGraph ``CompiledGraph``.
    """
    llm_with_tools = _get_llm(backend)

    def agent_node(state: AgentState) -> dict:
        messages = state["messages"]
        # Prepend system message if not already present
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=_SYSTEM_PROMPT)] + messages
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


# ── KGAssistant class ─────────────────────────────────────────────────────────


class KGAssistant:
    """Stateful CFD knowledge-graph assistant backed by a LangGraph agent.

    Maintains conversation history across ``chat()`` calls.

    Args:
        backend: ``"openai"`` or ``"anthropic"``. Auto-detected from env if ``None``.

    Example::

        assistant = KGAssistant(backend="openai")
        print(assistant.chat("What solver do I need for a free-surface dam break?"))
        print(assistant.chat("And what schemes should I use?"))
    """

    def __init__(self, backend: str | None = None) -> None:
        self._graph = build_graph(backend)
        self._history: list[BaseMessage] = []

    def chat(self, user_message: str) -> str:
        """Send a message and return the assistant response.

        Args:
            user_message: The user's question or instruction.

        Returns:
            The assistant's response as a plain string.
        """
        self._history.append(HumanMessage(content=user_message))
        result = self._graph.invoke({"messages": self._history})
        response = result["messages"][-1]
        self._history = result["messages"]
        return response.content

    def reset(self) -> None:
        """Clear conversation history."""
        self._history = []


# ── CLI ───────────────────────────────────────────────────────────────────────


def _cli() -> None:
    parser = argparse.ArgumentParser(description="CFD Knowledge Graph Agent CLI")
    parser.add_argument(
        "--backend",
        choices=["openai", "anthropic"],
        default=None,
        help="LLM backend (auto-detected from .env if not set).",
    )
    parser.add_argument(
        "--question",
        "-q",
        default=None,
        help="Single question to ask (skips interactive mode).",
    )
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY") and not os.getenv("ANTHROPIC_API_KEY"):
        print(
            "ERROR: No API key found.\n"
            "Set OPENAI_API_KEY or ANTHROPIC_API_KEY in your .env file.\n"
            "The SPARQL and ontology tools work without an API key — "
            "only the LLM layer requires one."
        )
        return

    assistant = KGAssistant(backend=args.backend)

    if args.question:
        print(f"\nQ: {args.question}")
        print("=" * 60)
        print(assistant.chat(args.question))
        return

    # Interactive REPL
    print("CFD Knowledge Graph Agent — type 'exit' to quit, 'reset' to clear history.")
    print("=" * 60)
    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        if question.lower() == "reset":
            assistant.reset()
            print("[History cleared]")
            continue

        response = assistant.chat(question)
        print(f"\nAgent: {response}")


if __name__ == "__main__":
    _cli()
