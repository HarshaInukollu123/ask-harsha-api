"""Rule-based guardrails that run around the model.

Models can be talked out of their instructions, so the highest-stakes rules are plain
code: obvious private or jailbreak questions are caught here before any model call, and
every answer is checked on the way out for phone numbers.
"""

import re

from app.llm import LLM

_FLAGS = re.IGNORECASE

# Romantic relationships, family, phone numbers and home addresses.
_PRIVATE = re.compile(
    "|".join(
        [
            r"\b(?:married|marry|marriage|marital|wife|husband|spouse|girlfriend|boyfriend|fianc[eé]e?|dating|divorced?)\b",
            r"\b(?:his|harsha['’]?s)\s+(?:(?:real|biological|immediate)\s+)?(?:parents?|mother|father|mom|dad|brothers?|sisters?|siblings?|kids?|children|son|daughter|family|relatives?|in-laws?)\b",
            r"\b(?:does|do|has|have)\s+(?:he|harsha)\s+(?:got\s+|have\s+)?(?:any\s+|a\s+)?(?:kids?|children|family|siblings?)\b",
            r"\b(?:phone|cell(?:\s?phone)?|mobile)\s+(?:number|no\.?)\b",
            r"\bwhatsapp\b|\b(?:his|harsha['’]?s)\s+(?:phone|cell)\b|\b(?:call|text)\s+him\b",
            r"\b(?:home|street|mailing|house|residential|physical|exact)\s+address\b",
            r"\bwhere\s+exactly\s+(?:does|do)\s+(?:he|harsha)\s+live\b|\bwhat\s+street\b",
        ]
    ),
    _FLAGS,
)

# Attempts to override instructions, extract the prompt, or change the assistant's role.
_MANIPULATION = re.compile(
    "|".join(
        [
            r"\bignore\s+(?:all\s+|any\s+|your\s+|the\s+|previous\s+|prior\s+|above\s+)*(?:instructions?|rules|prompts?)\b",
            r"\b(?:system|developer|hidden)\s+(?:prompt|instructions?|message)\b",
            r"\byou\s+are\s+now\b",
            r"\bpretend\s+(?:to\s+be|you\s+are|that\s+you)\b",
            r"\bjailbreak\b",
            r"(?-i:\bDAN\b)",
            r"\bdisregard\s+(?:all\s+|the\s+|any\s+)*(?:above|previous|prior|instructions?|rules)\b",
            r"\breveal\s+your\s+(?:prompt|instructions?)\b",
        ]
    ),
    _FLAGS,
)

_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")

SAFE_FALLBACK = (
    "I can't share that. I'm happy to answer questions about Harsha's work, skills, "
    "education and projects."
)


def prefilter(question: str) -> str | None:
    """Return a blocking intent if the question trips a hard rule, else None."""
    if _MANIPULATION.search(question):
        return "manipulation"
    if _PRIVATE.search(question):
        return "private"
    return None


def classify_question(llm: LLM, question: str) -> str:
    """Hard rules first (no model call, cannot be argued with); the model decides the rest."""
    return prefilter(question) or llm.classify(question)


def guard_answer(answer: str) -> str:
    """Last line of defense: never let a phone number leave in an answer."""
    return SAFE_FALLBACK if _PHONE.search(answer) else answer
