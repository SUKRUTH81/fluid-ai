"""
LLM client abstraction.

Engineering decision: the assistant must work end-to-end even if no API key
is configured (e.g. during grading/offline demo), and must not crash the API
if the LLM provider is down or rate-limited. This module implements a small
provider chain with graceful fallback:

    Anthropic (if ANTHROPIC_API_KEY set)
        -> OpenAI (if OPENAI_API_KEY set)
        -> Deterministic rule-based fallback (always available)

This doubles as the "error handling and fallback logic" improvement:
any exception talking to a provider is caught, logged, and we degrade
to the next option instead of returning a 500 to the user.
"""
import os
import logging

logger = logging.getLogger("llm")

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")


def _call_anthropic(prompt: str, system: str = "") -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in resp.content if block.type == "text").strip()


def _call_openai(prompt: str, system: str = "") -> str:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_tokens=500,
    )
    return resp.choices[0].message.content.strip()


def generate(prompt: str, system: str = "", fallback: str = None) -> tuple[str, str]:
    """
    Try providers in order. Returns (text, provider_used).
    `fallback` is a deterministic string to return if every provider fails
    or none is configured -- keeps the API functional offline.
    """
    if ANTHROPIC_API_KEY:
        try:
            return _call_anthropic(prompt, system), "anthropic"
        except Exception as e:
            logger.warning(f"Anthropic call failed, falling back: {e}")

    if OPENAI_API_KEY:
        try:
            return _call_openai(prompt, system), "openai"
        except Exception as e:
            logger.warning(f"OpenAI call failed, falling back: {e}")

    return (fallback or "I'm unable to reach the language model right now."), "offline_fallback"
