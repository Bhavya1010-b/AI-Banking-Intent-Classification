"""Lightweight, dependency-free PII detection and redaction for banking customer queries.

Patterns are intentionally conservative (favor false positives over leaking PII) since
this sits in front of a model that only needs intent, not the underlying identifiers.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

# Order matters: more specific / higher-risk patterns run before looser ones so a
# card number isn't first swallowed by the generic phone-number pattern, etc.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("cvv", re.compile(r"\b(?:CVV|CVC|CVV2)\s*(?:is|was|:|-)?\s*\d{3,4}\b", re.IGNORECASE)),
    ("pin", re.compile(r"\bPIN\s*(?:is|was|:|-)?\s*\d{4,6}\b", re.IGNORECASE)),
    ("credit_card", re.compile(r"\b\d(?:[ -]?\d){12,15}\b")),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("passport", re.compile(r"\b[A-Z]{1,2}\d{6,9}\b")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[A-Za-z]{2,}\b")),
    ("phone", re.compile(r"\b(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b")),
    ("date_of_birth", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b")),
    ("ip_address", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    (
        "street_address",
        re.compile(
            r"\b\d{1,6}[A-Za-z]?\s+[A-Za-z0-9.\s]+?\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|"
            r"Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)\b",
            re.IGNORECASE,
        ),
    ),
    ("named_person", re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Miss)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b")),
    ("zip_code", re.compile(r"\b\d{5}(?:-\d{4})?\b")),
]

_HASHABLE = {"email", "phone"}


@dataclass
class RedactionResult:
    original_text: str
    redacted_text: str
    found: dict[str, list[str]] = field(default_factory=dict)


def _hash_token(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return f"[HASH:{digest}]"


def redact_pii(text: str, hash_identifiers: bool = False) -> RedactionResult:
    """Detect and mask PII in ``text``.

    By default every match is replaced with a ``[CATEGORY REDACTED]`` placeholder.
    When ``hash_identifiers`` is True, low-risk identifiers (email, phone) are instead
    replaced with a stable truncated SHA-256 hash so repeat mentions of the same
    identifier stay linkable without exposing the raw value.
    """
    redacted = text
    found: dict[str, list[str]] = {}

    for category, pattern in _PATTERNS:
        matches = pattern.findall(redacted)
        if not matches:
            continue
        found[category] = matches

        def _replacement(match: re.Match[str], category: str = category) -> str:
            value = match.group(0)
            if hash_identifiers and category in _HASHABLE:
                return _hash_token(value)
            return f"[{category.upper().replace('_', ' ')} REDACTED]"

        redacted = pattern.sub(_replacement, redacted)

    return RedactionResult(original_text=text, redacted_text=redacted, found=found)
