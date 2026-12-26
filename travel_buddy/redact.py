"""
CONCEPT: Input redaction
------------------------
Plain code (no LLM) that removes secrets from a message BEFORE it enters the
graph. The order matters: once a message is inside the graph it is sent to
Gemini, saved in Postgres by the checkpointer and traced to LangSmith, so a
guardrail node would already be too late to keep a password out of them.

Patterns only catch common ways of writing a secret ("my password is ...").
Treat this as a safety net, not a guarantee.
"""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CARD = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
# "password is X", "password: X", or "password X" when X contains a digit.
PASSWORD = re.compile(
    r"(\b(?:passwords?|passcode|pwd|pin|cvv|cvc)\b(?:\s+code)?|كلمة\s+(?:السر|المرور)|الباسورد)"
    r"(\s*(?:[:=]|\bis\b|\bare\b|هي|هو)\s*|\s+(?=\S*\d))(\S+)",
    re.IGNORECASE,
)
PASSPORT = re.compile(
    r"(\bpassport\b(?:\s+(?:number|no\.?))?\s*(?:[:=#]|\bis\b)?\s*)(?=[A-Z]*\d)([A-Z0-9]{6,9})\b",
    re.IGNORECASE,
)


def _is_card_number(text: str) -> bool:
    """Luhn checksum, so phone or booking numbers are rarely mistaken for cards."""
    digits = [int(c) for c in text if c.isdigit()][::-1]
    return sum(d if i % 2 == 0 else sum(divmod(d * 2, 10)) for i, d in enumerate(digits)) % 10 == 0


def redact(text: str) -> str:
    """Replace emails, passwords, card and passport numbers with placeholders."""
    text = EMAIL.sub("[email removed]", text)
    text = CARD.sub(lambda m: "[card number removed]" if _is_card_number(m[0]) else m[0], text)
    text = PASSWORD.sub(r"\1\2[password removed]", text)
    return PASSPORT.sub(r"\1[passport number removed]", text)
