from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


# ─── Document content types the Router can classify ──────────────────────────

CONTENT_TYPES = [
    "blog_post",
    "technical_article",
    "tutorial",
    "essay",
    "report",
    "documentation",
    "newsletter",
]

# Expected markdown structure templates keyed by content type
STRUCTURE_TEMPLATES: dict[str, str] = {
    "blog_post": (
        "# Title\n"
        "## Introduction\n"
        "## Main body (2–4 sections with ##)\n"
        "## Conclusion\n"
    ),
    "technical_article": (
        "# Title\n"
        "## Abstract\n"
        "## Introduction\n"
        "## Background / Related Work\n"
        "## Methodology / Approach\n"
        "## Results / Discussion\n"
        "## Conclusion\n"
        "## References\n"
    ),
    "tutorial": (
        "# Title\n"
        "## Overview\n"
        "## Prerequisites\n"
        "## Step-by-step instructions (numbered ##)\n"
        "## Conclusion / Next Steps\n"
    ),
    "essay": (
        "# Title\n"
        "## Introduction / Thesis\n"
        "## Supporting argument 1\n"
        "## Supporting argument 2\n"
        "## Counter-argument & rebuttal\n"
        "## Conclusion\n"
    ),
    "report": (
        "# Title\n"
        "## Executive Summary\n"
        "## Introduction\n"
        "## Findings\n"
        "## Analysis\n"
        "## Recommendations\n"
        "## Conclusion\n"
    ),
    "documentation": (
        "# Title\n"
        "## Overview\n"
        "## Installation / Setup\n"
        "## Usage\n"
        "## API Reference (if applicable)\n"
        "## Troubleshooting\n"
    ),
    "newsletter": (
        "# Newsletter Title – Issue #N\n"
        "## Opening note\n"
        "## Main story / Feature\n"
        "## Quick updates (bullet list)\n"
        "## Closing\n"
    ),
}


# ─── LangGraph state ──────────────────────────────────────────────────────────

class EditorialState(TypedDict):
    # Input
    seed_text: str

    # Router output
    content_type: str
    structure_template: str

    # Working draft (mutated across iterations)
    draft_markdown: str

    # Auditor output
    audit_findings: list[str]       # Specific structural deviations found
    has_deviations: bool

    # Human-in-the-loop
    human_decision: Optional[str]   # "approve" | "reject"
    human_notes: Optional[str]      # Free-text notes from the reviewer

    # Control
    iteration_count: int            # Auditor ↔ Writer cycles so far

    # Final output
    final_markdown: str
