"""
Builds the "Guardián estructural" LangGraph workflow.

Graph topology (mirrors the diagram exactly):

    START
      │
      ▼
   [texto]          ← ReflectionAgent: generate initial draft
      │
      ▼
   [router]         ← classify content type, attach structure template
      │
      ▼
   [auditor] ◄──────────────────────────────────────┐
      │                                              │
      ├── no_deviations ──────────────────────► END  │
      │                                              │
      ├── max_iterations_reached ─────────────► END  │
      │                                              │
      └── has_deviations                             │
               │                                     │
               ▼                                     │
        [human_decision]   ← interrupt() pause       │
               │                                     │
               ├── reject ──────────────────────► END│
               │                                     │
               └── approve                           │
                       │                             │
                       ▼                             │
               [ajustar_texto] ──────────────────────┘

State is persisted in an in-memory MemorySaver checkpoint store so that
interrupted workflows can be resumed by thread_id.
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.nodes import (
    ajustar_texto_node,
    auditor_node,
    human_decision_node,
    route_after_audit,
    route_after_human,
    router_node,
    texto_node,
)
from app.state import EditorialState

# ── Shared in-memory checkpoint store ────────────────────────────────────────
# Replace with SqliteSaver / RedisSaver for production persistence.
memory = MemorySaver()


def build_graph():
    """Compile and return the editorial workflow graph."""
    builder = StateGraph(EditorialState)

    # ── Nodes ─────────────────────────────────────────────────────────────
    builder.add_node("texto", texto_node)
    builder.add_node("router", router_node)
    builder.add_node("auditor", auditor_node)
    builder.add_node("human_decision", human_decision_node)
    builder.add_node("ajustar_texto", ajustar_texto_node)

    # ── Edges ─────────────────────────────────────────────────────────────
    builder.add_edge(START, "texto")
    builder.add_edge("texto", "router")
    builder.add_edge("router", "auditor")

    builder.add_conditional_edges(
        "auditor",
        route_after_audit,
        {
            "no_deviations": END,
            "max_iterations_reached": END,
            "has_deviations": "human_decision",
        },
    )

    builder.add_conditional_edges(
        "human_decision",
        route_after_human,
        {
            "approve": "ajustar_texto",
            "reject": END,
        },
    )

    builder.add_edge("ajustar_texto", "auditor")

    return builder.compile(checkpointer=memory)


# Singleton graph instance shared across FastAPI requests
graph = build_graph()
