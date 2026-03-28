"""
Thin wrapper around LiteLLM (1.82.0) used by all workflow nodes.

All calls go through `chat()` / `async_chat()` so the rest of the code
is insulated from LiteLLM's API surface.
"""
from __future__ import annotations

from typing import Any

import litellm

from app.config import settings

# Suppress LiteLLM's verbose success logging
litellm.success_callback = []
litellm.set_verbose = False


def _build_messages(system: str, user: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def chat(system: str, user: str, **kwargs: Any) -> str:
    """Synchronous LiteLLM completion. Returns the assistant message text."""
    response = litellm.completion(
        model=settings.llm_model,
        messages=_build_messages(system, user),
        temperature=settings.llm_temperature,
        **kwargs,
    )
    return response.choices[0].message.content.strip()


async def async_chat(system: str, user: str, **kwargs: Any) -> str:
    """Async LiteLLM completion. Returns the assistant message text."""
    response = await litellm.acompletion(
        model=settings.llm_model,
        messages=_build_messages(system, user),
        temperature=settings.llm_temperature,
        **kwargs,
    )
    return response.choices[0].message.content.strip()
