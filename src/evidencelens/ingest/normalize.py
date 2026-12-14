"""Text normalization applied to every parsed block.

Normalization happens per block *before* spans are computed, so character
offsets always refer to the normalized text that is actually stored and
quoted later.
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"[ \t]+")


def normalize_block(text: str, *, preserve_layout: bool = False) -> str:
    """Normalize one block of extracted text.

    ``preserve_layout`` keeps leading indentation (code blocks); everything
    else is collapsed to single spaces and trimmed per line. Blank-line runs
    are collapsed and blank edges removed.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    text = text.replace("\ufeff", "")
    text = unicodedata.normalize("NFC", text)

    if preserve_layout:
        lines = [line.rstrip() for line in text.split("\n")]
    else:
        lines = [_WHITESPACE.sub(" ", line).strip() for line in text.split("\n")]

    out: list[str] = []
    for line in lines:
        if not line:
            if out and out[-1] == "":
                continue
            out.append("")
        else:
            out.append(line)

    while out and out[-1] == "":
        out.pop()
    while out and out[0] == "":
        out.pop(0)
    return "\n".join(out)
