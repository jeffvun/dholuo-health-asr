"""Text normalisation for Dholuo transcripts.

Applied identically to training targets, references and model hypotheses so
that WER/CER measure recognition errors, not formatting differences.

Rules (documented in the concept paper, Section 4):
  1. Unicode NFC normalisation.
  2. Unify apostrophe variants (’ ‘ ` ´ ʼ) to ASCII ' — Dholuo orthography
     uses apostrophes in some words, e.g. ng'ato ("someone").
  3. Remove transcription annotations: [noise], <unk>, (laughter), {cough}.
  4. Lower-case.
  5. Remove punctuation except word-internal apostrophes and hyphens.
  6. Collapse whitespace.
Digits are kept (spelling them out needs a Dholuo number grammar; noted as a
limitation).
"""
from __future__ import annotations

import re
import unicodedata

_APOSTROPHES = re.compile(r"[’‘`´ʼʻ]")
_ANNOTATIONS = re.compile(r"\[[^\]]*\]|<[^>]*>|\([^)]*\)|\{[^}]*\}")
# keep letters (any script), digits, apostrophe, hyphen, whitespace
_NON_WORD = re.compile(r"[^\w\s'\-]", flags=re.UNICODE)
_UNDERSCORE = re.compile(r"_")
_EDGE_PUNCT = re.compile(r"(?<!\w)['\-]+|['\-]+(?!\w)")
_SPACES = re.compile(r"\s+")


def normalize_text(text: str | None) -> str:
    """Normalise one Dholuo transcript. Returns '' for None/empty input."""
    if not text:
        return ""
    t = unicodedata.normalize("NFC", str(text))
    t = _APOSTROPHES.sub("'", t)
    t = _ANNOTATIONS.sub(" ", t)
    t = t.lower()
    t = _NON_WORD.sub(" ", t)
    t = _UNDERSCORE.sub(" ", t)
    t = _EDGE_PUNCT.sub(" ", t)  # drop apostrophes/hyphens not inside a word
    t = _SPACES.sub(" ", t).strip()
    return t


if __name__ == "__main__":
    for s in ["Ng’ato  nyalo konyo?", "[noise] Ber ahinya!! (laughter)", "  -dhako- "]:
        print(repr(s), "->", repr(normalize_text(s)))
