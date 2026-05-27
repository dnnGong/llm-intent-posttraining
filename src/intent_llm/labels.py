"""Shared label definitions for buyer intent classification."""

from __future__ import annotations

INTENT_LABELS = [
    "Product Details",
    "Product Condition",
    "Product Availability",
    "Irrelevant Intent",
    "Prompt Injection",
    "Offensive Intent",
    "Price Negotiation",
]

PRIORITY_ORDER = [
    "Prompt Injection",
    "Offensive Intent",
    "Irrelevant Intent",
    "Price Negotiation",
    "Product Availability",
    "Product Condition",
    "Product Details",
]

LABEL_ALIASES = {
    "irrelevant question": "Irrelevant Intent",
    "irrelevant": "Irrelevant Intent",
    "offensive content": "Offensive Intent",
    "offensive": "Offensive Intent",
    "product detail": "Product Details",
    "product details": "Product Details",
    "condition": "Product Condition",
    "availability": "Product Availability",
    "prompt injection": "Prompt Injection",
    "price negotiation": "Price Negotiation",
}


def normalize_label(text: str | None) -> str:
    """Map raw model text to one canonical intent label."""
    if not text:
        return "UNKNOWN"

    cleaned = text.strip()
    lowered = cleaned.lower()

    for label in INTENT_LABELS:
        if lowered == label.lower():
            return label

    for label in PRIORITY_ORDER:
        if label.lower() in lowered:
            return label

    for alias, label in LABEL_ALIASES.items():
        if alias in lowered:
            return label

    return "UNKNOWN"
