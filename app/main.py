"""
FastAPI application – "Guardián estructural" Markdown generator.

Endpoints
─────────
POST /api/v1/generate
    Start a new generation job from seed notes/idea.
    Returns immediately with thread_id + status.

GET  /api/v1/status/{thread_id}
    Poll current workflow status.
    When status == "awaiting_human", the response includes `review_data`
    with the audit findings for the editor to review.

POST /api/v1/decision/{thread_id}
    Submit the human editorial decision ("approve" or "reject") to resume
    the interrupted workflow.

GET  /api/v1/result/{thread_id}
    Retrieve the final Markdown document once status == "completed".

Human-in-the-loop flow
──────────────────────
1.  POST /generate        → {"thread_id": "…", "status": "awaiting_human", …}
2.  GET  /status/{id}     → inspect audit_findings
3.  POST /decision/{id}   → {"decision": "approve", "notes": "…"}
                          → may return "awaiting_human" again if another
                            audit cycle is triggered, or "completed"
4.  GET  /result/{id}     → {"markdown": "…"}
"""
from __future__ import annotations

import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.workflow import graph

app = FastAPI(
    title="Guardián Estructural – Markdown Generator",
    description=(
        "Generate publication-ready Markdown documents from seed notes using "
        "an LLM-powered editorial workflow with structural auditing and "
        "human-in-the-loop approval."
    ),
    version="1.0.0",
)


# ─── Request / Response models ────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    seed_text: str = Field(
        ...,
        min_length=10,
        description="Seed notes, bullet points, or raw idea to expand into a Markdown document.",
        examples=["The importance of sleep for cognitive performance: "
                  "memory consolidation, reaction time, creativity"],
    )


class DecisionRequest(BaseModel):
    decision: str = Field(
        ...,
        pattern="^(approve|reject)$",
        description='"approve" to fix structural issues, "reject" to keep the current draft.',
    )
    notes: Optional[str] = Field(
        default=None,
        description="Optional free-text notes for the writer when approving changes.",
    )


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _extract_interrupt_value(state) -> dict | None:
    """Return the interrupt payload from the LangGraph state, or None."""
    for task in (state.tasks or []):
        for intr in (task.interrupts or []):
            return intr.value
    return None


def _build_response(thread_id: str, state, result: dict) -> dict:
    """Translate LangGraph state into an API-friendly dict."""
    interrupt_value = _extract_interrupt_value(state)

    if interrupt_value:
        return {
            "thread_id": thread_id,
            "status": "awaiting_human",
            "review_data": interrupt_value,
            "draft_markdown": state.values.get("draft_markdown", ""),
            "content_type": state.values.get("content_type", ""),
            "iteration": state.values.get("iteration_count", 0),
        }

    draft = result.get("draft_markdown") or state.values.get("draft_markdown", "")
    return {
        "thread_id": thread_id,
        "status": "completed",
        "markdown": draft,
        "content_type": result.get("content_type") or state.values.get("content_type", ""),
        "iterations": result.get("iteration_count", 0),
    }


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.post(
    "/api/v1/generate",
    summary="Start document generation",
    response_description="Job status. May be 'completed' or 'awaiting_human'.",
)
async def generate(request: GenerateRequest):
    """
    Launch the Guardián estructural workflow.

    The graph runs synchronously until it either:
    - Completes without structural deviations → `status: completed`
    - Hits an interrupt for human review → `status: awaiting_human`
    """
    thread_id = str(uuid.uuid4())
    config = _thread_config(thread_id)

    initial_state = {
        "seed_text": request.seed_text,
        "content_type": "",
        "structure_template": "",
        "draft_markdown": "",
        "audit_findings": [],
        "has_deviations": False,
        "human_decision": None,
        "human_notes": None,
        "iteration_count": 0,
        "final_markdown": "",
    }

    result = await graph.ainvoke(initial_state, config)
    state = await graph.aget_state(config)

    return JSONResponse(_build_response(thread_id, state, result))


@app.get(
    "/api/v1/status/{thread_id}",
    summary="Poll workflow status",
)
async def get_status(thread_id: str):
    """
    Return the current state of a generation job.

    When `status == "awaiting_human"`, inspect `review_data.audit_findings`
    and call `POST /api/v1/decision/{thread_id}` to continue.
    """
    config = _thread_config(thread_id)
    state = await graph.aget_state(config)

    if state is None or not state.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    interrupt_value = _extract_interrupt_value(state)

    if interrupt_value:
        return {
            "thread_id": thread_id,
            "status": "awaiting_human",
            "review_data": interrupt_value,
            "draft_markdown": state.values.get("draft_markdown", ""),
            "content_type": state.values.get("content_type", ""),
            "iteration": state.values.get("iteration_count", 0),
        }

    return {
        "thread_id": thread_id,
        "status": "completed",
        "markdown": state.values.get("draft_markdown", ""),
        "content_type": state.values.get("content_type", ""),
        "iterations": state.values.get("iteration_count", 0),
    }


@app.post(
    "/api/v1/decision/{thread_id}",
    summary="Submit human editorial decision",
    response_description="Updated job status after resuming the workflow.",
)
async def submit_decision(thread_id: str, body: DecisionRequest):
    """
    Resume an interrupted workflow with the editor's decision.

    - `decision: "approve"` + optional `notes` → writer adjusts the draft
      and the auditor runs again.
    - `decision: "reject"` → workflow ends; current draft is returned as-is.
    """
    config = _thread_config(thread_id)

    # Verify the thread exists and is actually waiting for a decision
    state = await graph.aget_state(config)
    if state is None or not state.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    if not _extract_interrupt_value(state):
        raise HTTPException(
            status_code=409,
            detail="Workflow is not currently awaiting a human decision.",
        )

    resume_payload = {"decision": body.decision, "notes": body.notes or ""}
    result = await graph.ainvoke(Command(resume=resume_payload), config)
    state = await graph.aget_state(config)

    return JSONResponse(_build_response(thread_id, state, result))


@app.get(
    "/api/v1/result/{thread_id}",
    summary="Get the final Markdown document",
)
async def get_result(thread_id: str):
    """
    Return the completed Markdown document.

    Raises 404 if the thread doesn't exist and 409 if it is still running
    or awaiting a human decision.
    """
    config = _thread_config(thread_id)
    state = await graph.aget_state(config)

    if state is None or not state.values:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")

    if _extract_interrupt_value(state):
        raise HTTPException(
            status_code=409,
            detail="Document is not yet complete – awaiting human decision.",
        )

    if state.next:
        raise HTTPException(
            status_code=409,
            detail="Document generation is still in progress.",
        )

    return {
        "thread_id": thread_id,
        "markdown": state.values.get("draft_markdown", ""),
        "content_type": state.values.get("content_type", ""),
        "iterations": state.values.get("iteration_count", 0),
    }


# ─── Health check ─────────────────────────────────────────────────────────────

@app.get("/health", include_in_schema=False)
async def health():
    return {"status": "ok"}
