"""Transform LLM/cached output into voice-appropriate text.

Handles:
- Number rounding ("$47,230" → "about forty-seven thousand")
- Markdown stripping
- Concise, narrative style enforcement
- Proactive suggestions for early turns
"""

import re
from typing import Optional


def compose_for_voice(text: str, turn_count: int = 0) -> str:
    """Transform text into voice-friendly format.

    Args:
        text: Raw text (may contain markdown, precise numbers, etc.)
        turn_count: Current turn number (for proactive suggestions).

    Returns:
        Clean, spoken-language text.
    """
    text = strip_markdown(text)
    text = humanize_numbers(text)
    text = clean_for_speech(text)
    return text


def strip_markdown(text: str) -> str:
    """Remove markdown formatting that doesn't work in speech."""
    # Remove headers
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"_(.+?)_", r"\1", text)
    # Remove code blocks
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    # Remove bullet points
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)
    # Remove numbered lists formatting
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)
    # Remove horizontal rules
    text = re.sub(r"^-{3,}$", "", text, flags=re.MULTILINE)
    # Remove links, keep text
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    # Collapse multiple newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def humanize_numbers(text: str) -> str:
    """Round large numbers to natural spoken form."""
    def _replace_dollar(match: re.Match) -> str:
        raw = match.group(1).replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            return match.group(0)
        return _humanize_dollar(val)

    def _replace_plain_number(match: re.Match) -> str:
        raw = match.group(0).replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            return match.group(0)
        # Only humanize numbers > 999
        if val < 1000:
            return match.group(0)
        return _humanize_plain(val)

    # Dollar amounts: $1,234.56 or $1234
    text = re.sub(r"\$([0-9,]+(?:\.\d{1,2})?)", _replace_dollar, text)

    # Large plain numbers with commas: 1,234 or 12,345
    text = re.sub(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b", _replace_plain_number, text)

    # Percentages: keep 1 decimal
    def _round_pct(match: re.Match) -> str:
        val = float(match.group(1))
        if val == int(val):
            return f"{int(val)}%"
        return f"{val:.1f}%"

    text = re.sub(r"(\d+\.\d+)%", _round_pct, text)

    return text


def _humanize_dollar(val: float) -> str:
    """Convert a dollar amount to spoken form."""
    if val >= 1_000_000:
        rounded = val / 1_000_000
        if rounded == int(rounded):
            return f"about {int(rounded)} million dollars"
        return f"about {rounded:.1f} million dollars"
    elif val >= 10_000:
        rounded = round(val / 1000)
        return f"about {rounded} thousand dollars"
    elif val >= 1_000:
        rounded = round(val / 1000, 1)
        if rounded == int(rounded):
            return f"about {int(rounded)} thousand dollars"
        return f"about {rounded} thousand dollars"
    elif val >= 100:
        return f"${int(round(val))}"
    else:
        return f"${val:.2f}"


def _humanize_plain(val: float) -> str:
    """Convert a plain number to spoken form."""
    if val >= 1_000_000:
        rounded = val / 1_000_000
        if rounded == int(rounded):
            return f"about {int(rounded)} million"
        return f"about {rounded:.1f} million"
    elif val >= 10_000:
        rounded = round(val / 1000)
        return f"about {rounded} thousand"
    elif val >= 1_000:
        rounded = round(val / 1000, 1)
        if rounded == int(rounded):
            return f"about {int(rounded)} thousand"
        return f"about {rounded} thousand"
    return str(int(round(val)))


def clean_for_speech(text: str) -> str:
    """Final cleanup for TTS consumption."""
    # Remove extra whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse multiple periods/dots
    text = re.sub(r"\.{2,}", ".", text)
    # Ensure sentences end with proper punctuation
    text = text.strip()
    if text and text[-1] not in ".!?":
        text += "."
    # Remove empty lines
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    text = " ".join(lines)
    return text


def add_proactive_suggestion(text: str, turn_count: int) -> str:
    """Append a proactive suggestion for early turns."""
    from voice.prompts_voice import PROACTIVE_SUGGESTIONS

    if turn_count <= 2 and len(PROACTIVE_SUGGESTIONS) > 0:
        suggestion = PROACTIVE_SUGGESTIONS[min(turn_count, len(PROACTIVE_SUGGESTIONS) - 1)]
        return f"{text} {suggestion}"
    return text
