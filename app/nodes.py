"""
LangGraph nodes that implement the "Guardián estructural" editorial workflow:

    Inicio
      └─► Texto   ─► Router ─► Auditor
                                  │
                           ┌──────┴────────┐
                        deviations?       NO → END (publish)
                           │ YES
                      human_decision
                      ┌────┴─────┐
                  APPROVE     REJECT
                     │           └─► END
               ajustar_texto
                     └─► Auditor  (loop)

The `texto` node uses agent-patterns' ReflectionAgent to produce a
high-quality first draft.  Every other node calls LiteLLM directly.
"""
from __future__ import annotations

import json
import logging

from langgraph.types import interrupt

from app.config import settings
from app.llm import async_chat
from app.state import CONTENT_TYPES, STRUCTURE_TEMPLATES, EditorialState

logger = logging.getLogger(__name__)


# ─── helpers ─────────────────────────────────────────────────────────────────

def _try_parse_json(text: str) -> dict | list | None:
    """Extract the first JSON object/array from an LLM response."""
    import re
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    raw = match.group(1) if match else text
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


# ─── Node 1 – Texto (draft generation) ──────────────────────────────────────

async def texto_node(state: EditorialState) -> dict:
    """
    Generate an initial structured Markdown draft from the seed text/idea.

    Attempts to use agent-patterns' ReflectionAgent (generate → critique →
    refine) for a higher-quality first draft.  Falls back to a single
    LiteLLM call if the library is not available or fails.
    """
    seed = state["seed_text"]

    draft = await _reflection_generate(seed)

    return {
        "draft_markdown": draft,
        "iteration_count": 0,
        "human_decision": None,
        "human_notes": None,
    }


async def _reflection_generate(seed_text: str) -> str:
    """
    Implements the Reflection pattern (generate → critique → refine).

    First tries agent-patterns' ReflectionAgent; if unavailable falls back
    to an inline two-cycle reflection using LiteLLM.
    """
    try:
        return await _reflection_via_agent_patterns(seed_text)
    except Exception as exc:
        logger.warning(
            "agent-patterns ReflectionAgent unavailable (%s). "
            "Falling back to inline reflection.",
            exc,
        )
        return await _reflection_inline(seed_text)


async def _reflection_via_agent_patterns(seed_text: str) -> str:
    """Use agent-patterns ReflectionAgent (synchronous – run in thread pool)."""
    import asyncio
    from functools import partial

    # agent-patterns uses sync API; we run it in the default thread pool
    # so we do not block the event loop.
    from agent_patterns.patterns.reflection_agent import ReflectionAgent  # type: ignore

    agent = ReflectionAgent(
        llm_configs={
            "default": {
                "model": settings.llm_model,
                "temperature": settings.llm_temperature,
            }
        },
        max_reflection_cycles=2,
    )

    prompt = (
        "You are an expert writer and content strategist.\n\n"
        "Generate a complete, well-structured Markdown document from the "
        "following seed notes or idea.  The document should have a clear "
        "title, logical sections with ## headings, and be ready for editorial "
        "review.\n\n"
        f"SEED:\n{seed_text}"
    )

    loop = asyncio.get_event_loop()
    draft: str = await loop.run_in_executor(None, partial(agent.run, prompt))
    return draft


async def _reflection_inline(seed_text: str) -> str:
    """
    Two-cycle reflection using LiteLLM directly.

    Cycle 1 – Generate:  produce initial Markdown draft.
    Cycle 2 – Critique:  identify weaknesses.
    Cycle 3 – Refine:    produce improved draft addressing the critique.
    """
    # ── Cycle 1: generate ──────────────────────────────────────────────────
    draft = await async_chat(
        system=(
            "You are an expert writer and content strategist. "
            "Your task is to transform seed notes or an idea into a "
            "complete, well-structured Markdown document."
        ),
        user=(
            "Generate a Markdown document from the following seed notes/idea. "
            "Use a clear # title, ## section headings, and well-developed "
            "paragraphs.  Output ONLY the Markdown document.\n\n"
            f"SEED:\n{seed_text}"
        ),
    )

    # ── Cycle 2: critique ─────────────────────────────────────────────────
    critique = await async_chat(
        system=(
            "You are a rigorous editor. "
            "Critique the provided draft for clarity, structure, depth, and "
            "completeness.  List specific improvements needed."
        ),
        user=f"DRAFT:\n{draft}",
    )

    # ── Cycle 3: refine ───────────────────────────────────────────────────
    refined = await async_chat(
        system=(
            "You are an expert writer. "
            "Revise the draft addressing every point in the critique. "
            "Output ONLY the improved Markdown document."
        ),
        user=f"ORIGINAL DRAFT:\n{draft}\n\nCRITIQUE:\n{critique}",
    )

    return refined


# ─── Node 2 – Router (classification) ────────────────────────────────────────

async def router_node(state: EditorialState) -> dict:
    """
    Classify the draft into a content type and attach the expected structure
    template so the Auditor knows what to check against.
    """
    types_list = ", ".join(CONTENT_TYPES)

    response = await async_chat(
        system=(
            "You are a content classification expert. "
            "Analyse the provided Markdown document and classify it into "
            f"exactly one of these types: {types_list}. "
            'Respond with a JSON object: {"content_type": "<type>"}.'
        ),
        user=f"DOCUMENT:\n{state['draft_markdown']}",
    )

    parsed = _try_parse_json(response)
    content_type = (
        parsed.get("content_type", "blog_post")
        if isinstance(parsed, dict)
        else "blog_post"
    )

    # Fallback if LLM hallucinated an unknown type
    if content_type not in CONTENT_TYPES:
        content_type = "blog_post"

    template = STRUCTURE_TEMPLATES[content_type]

    return {
        "content_type": content_type,
        "structure_template": template,
    }


# ─── Node 3 – Auditor (structural audit) ─────────────────────────────────────

async def auditor_node(state: EditorialState) -> dict:
    """
    Compare the draft against the expected structure template.
    Return a list of structural deviations (empty list = no issues).
    """
    response = await async_chat(
        system=(
            "You are a strict structural editor (Auditor). "
            "Compare the DRAFT against the EXPECTED STRUCTURE and identify "
            "every structural deviation: missing sections, wrong heading "
            "levels, missing introduction/conclusion, thin content, etc. "
            "Be specific and concise. "
            "Respond with a JSON object:\n"
            '{"findings": ["<deviation 1>", "<deviation 2>", ...]}\n'
            "If there are no deviations respond with: "
            '{"findings": []}'
        ),
        user=(
            f"EXPECTED STRUCTURE:\n{state['structure_template']}\n\n"
            f"DRAFT:\n{state['draft_markdown']}"
        ),
    )

    parsed = _try_parse_json(response)
    findings: list[str] = (
        parsed.get("findings", []) if isinstance(parsed, dict) else []
    )
    # Remove empty strings
    findings = [f for f in findings if f and isinstance(f, str)]

    return {
        "audit_findings": findings,
        "has_deviations": len(findings) > 0,
    }


# ─── Node 4 – Human decision (interrupt) ────────────────────────────────────

def human_decision_node(state: EditorialState) -> dict:
    """
    Pause the workflow so a human editor can review the audit findings and
    decide whether to approve corrections or leave the document as-is.

    LangGraph's `interrupt()` serialises the review payload and suspends
    execution.  The workflow resumes when the caller supplies:
        Command(resume={"decision": "approve" | "reject", "notes": "..."})
    """
    review_payload = {
        "draft_markdown": state["draft_markdown"],
        "content_type": state["content_type"],
        "audit_findings": state["audit_findings"],
        "iteration": state["iteration_count"],
        "instructions": (
            'Resume with {"decision": "approve", "notes": "<your notes>"} '
            'to apply corrections, or {"decision": "reject"} to keep the '
            "current draft as-is."
        ),
    }

    decision_data: dict = interrupt(review_payload)

    return {
        "human_decision": decision_data.get("decision", "reject"),
        "human_notes": decision_data.get("notes", ""),
    }


# ─── Node 5 – Ajustar texto (text adjustment) ────────────────────────────────

async def ajustar_texto_node(state: EditorialState) -> dict:
    """
    Rewrite the draft to fix the structural deviations approved by the human
    editor.  Increment the iteration counter to guard against infinite loops.
    """
    findings_block = "\n".join(f"- {f}" for f in state["audit_findings"])
    notes_block = state.get("human_notes") or "(no additional notes)"

    adjusted = await async_chat(
        system=(
            "You are an expert writer and editor. "
            "Rewrite the provided Markdown draft to fix ALL listed structural "
            "issues.  Preserve the original content and voice as much as "
            "possible.  Output ONLY the revised Markdown document."
        ),
        user=(
            f"ORIGINAL DRAFT:\n{state['draft_markdown']}\n\n"
            f"STRUCTURAL ISSUES TO FIX:\n{findings_block}\n\n"
            f"EDITOR NOTES:\n{notes_block}"
        ),
    )

    return {
        "draft_markdown": adjusted,
        "iteration_count": state["iteration_count"] + 1,
        # Reset decision for next potential audit cycle
        "human_decision": None,
        "human_notes": None,
    }


# ─── Routing helpers (used as conditional edge functions) ────────────────────

def route_after_audit(state: EditorialState) -> str:
    """
    After the Auditor: branch on whether deviations were found, or whether
    we have hit the maximum iteration cap.
    """
    if not state["has_deviations"]:
        return "no_deviations"
    if state["iteration_count"] >= settings.max_audit_iterations:
        return "max_iterations_reached"
    return "has_deviations"


def route_after_human(state: EditorialState) -> str:
    """After the human decision node: approve → fix, reject → end."""
    if state.get("human_decision") == "approve":
        return "approve"
    return "reject"
