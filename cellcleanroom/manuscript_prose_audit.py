"""Mechanical citation and prose checks for the CellCleanroom manuscript."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


STOCK_PHRASES = (
    "it is important to note",
    "it is worth noting",
    "in today's rapidly evolving",
    "delve into",
    "a multifaceted",
    "plays a crucial role",
    "stands as a testament",
    "underscores the importance",
    "paves the way",
    "taken together, these findings underscore",
)


def _expand_citation_group(group: str) -> list[int]:
    values: list[int] = []
    for part in group.split(","):
        part = part.strip()
        if not part:
            continue
        match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
        if match:
            start, end = (int(value) for value in match.groups())
            if end < start:
                values.extend([start, end])
            else:
                values.extend(range(start, end + 1))
        else:
            values.extend(int(value) for value in re.findall(r"\d+", part))
    return values


def citation_audit(text: str) -> dict[str, Any]:
    if "## References" not in text:
        return {
            "first_appearance": [],
            "references": [],
            "ordered": False,
            "uncited": [],
            "undefined": [],
            "error": "missing References heading",
        }

    body, remainder = text.split("## References", 1)
    reference_text = remainder.split("## Figure Legends", 1)[0]
    cited: list[int] = []
    for match in re.finditer(r"\[([0-9,\-\s]+)\]", body):
        cited.extend(_expand_citation_group(match.group(1)))

    first_appearance = list(dict.fromkeys(cited))
    references = [int(value) for value in re.findall(r"(?m)^(\d+)\.\s", reference_text)]
    expected = list(range(1, len(references) + 1))
    return {
        "first_appearance": first_appearance,
        "references": references,
        "ordered": first_appearance == references == expected,
        "uncited": sorted(set(references) - set(cited)),
        "undefined": sorted(set(cited) - set(references)),
    }


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'-]*", text.lower())


def prose_style_audit(text: str, *, ngram_size: int = 8) -> dict[str, Any]:
    prose = text.split("## References", 1)[0]
    prose = re.sub(r"`[^`]*`", " ", prose)
    lower = prose.lower()
    stock_phrase_hits = sorted(phrase for phrase in STOCK_PHRASES if phrase in lower)

    repeated: Counter[tuple[str, ...]] = Counter()
    for paragraph in re.split(r"\n\s*\n", prose):
        if paragraph.lstrip().startswith("#"):
            continue
        tokens = _word_tokens(paragraph)
        repeated.update(
            tuple(tokens[index : index + ngram_size])
            for index in range(max(0, len(tokens) - ngram_size + 1))
        )
    repeated_ngrams = [
        {"text": " ".join(words), "count": count}
        for words, count in repeated.items()
        if count > 1
    ]
    repeated_ngrams.sort(key=lambda row: (-row["count"], row["text"]))

    duplicate_word_hits = sorted(
        set(
            match.group(1).lower()
            for match in re.finditer(r"\b([A-Za-z][A-Za-z'-]*)\s+\1\b", prose, re.I)
        )
    )

    paragraph_word_counts = [
        len(_word_tokens(paragraph))
        for paragraph in re.split(r"\n\s*\n", prose)
        if paragraph.strip() and not paragraph.lstrip().startswith("#")
    ]
    long_paragraphs = [
        {"paragraph_index": index + 1, "word_count": count}
        for index, count in enumerate(paragraph_word_counts)
        if count > 220
    ]

    sentence_starts: Counter[str] = Counter()
    for sentence in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", prose)):
        words = _word_tokens(sentence)
        if len(words) >= 3:
            sentence_starts[" ".join(words[:3])] += 1
    repeated_sentence_starts = [
        {"text": start, "count": count}
        for start, count in sentence_starts.most_common()
        if count >= 3
    ]

    return {
        "stock_phrase_hits": stock_phrase_hits,
        "repeated_ngrams": repeated_ngrams,
        "duplicate_word_hits": duplicate_word_hits,
        "long_paragraphs": long_paragraphs,
        "repeated_sentence_starts": repeated_sentence_starts,
        "nonbreaking_spaces": prose.count("\u00a0"),
        "zero_width_characters": len(re.findall(r"[\u200b-\u200d\ufeff]", prose)),
    }
