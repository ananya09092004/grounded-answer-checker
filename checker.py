"""Deterministic, lexical grounded-answer checking.

The module deliberately uses only the Python standard library.  It does not
attempt semantic inference: a verdict is based on explicit token overlap and
a small set of inspectable contradiction rules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Iterable


SUPPORTED = "SUPPORTED"
UNSUPPORTED = "UNSUPPORTED"
UNCERTAIN = "UNCERTAIN"

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "will", "with", "within",
}
_NEGATIONS = {"no", "not", "never", "none", "cannot", "cant", "without"}
_UNCERTAIN_MODALS = {"may", "might", "could", "possibly", "perhaps"}
_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
}
_VERBS = {
    "accept", "accepted", "approve", "approved", "are", "be", "became",
    "begin", "began", "cancel", "cancelled", "canceled", "close", "closed",
    "complete", "completed", "contains", "created", "declined", "decrease",
    "decreased", "did", "does", "enable", "enabled", "has", "have", "had",
    "increase", "increased", "is", "launch", "launched", "lead", "leads",
    "open", "opened", "provide", "provided", "reject", "rejected", "serve",
    "served", "start", "started", "support", "supports", "use", "used",
}
_OPPOSITES = {
    "approved": "rejected",
    "rejected": "approved",
    "accepted": "rejected",
    "cancelled": "launched",
    "canceled": "launched",
    "launched": "cancelled",
    "opened": "closed",
    "closed": "opened",
    "enabled": "disabled",
    "disabled": "enabled",
    "increased": "decreased",
    "decreased": "increased",
    "available": "unavailable",
    "unavailable": "available",
}


@dataclass(frozen=True)
class Passage:
    """A checkable, verbatim passage from the reference document."""

    identifier: str
    text: str


@dataclass(frozen=True)
class ClaimResult:
    """Public result for one extracted claim."""

    claim: str
    verdict: str
    evidence: str
    evidence_id: str
    reason: str
    mode: str = "fallback"
    retrieval_score: float | None = None
    entailment_score: float | None = None
    contradiction_score: float | None = None
    nli_label: str | None = None

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def read_input(path: str | Path) -> str:
    """Read a non-empty UTF-8 text or Markdown input file."""
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if not input_path.is_file():
        raise ValueError(f"Input path is not a file: {input_path}")
    if input_path.suffix.lower() not in {".txt", ".md", ".markdown"}:
        raise ValueError("Only .txt, .md, and .markdown inputs are supported")
    try:
        text = input_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"Input file is not valid UTF-8: {input_path}") from error
    if not text.strip():
        raise ValueError(f"Input file is empty: {input_path}")
    return text


def clean_markdown(text: str) -> str:
    """Remove basic Markdown decoration while retaining readable content."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"!?(\[[^\]]*\])\([^)]*\)", lambda m: m.group(1)[1:-1], text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        # Headings describe layout rather than claims; removing the whole line
        # avoids joining a heading onto the first answer sentence.
        if re.match(r"^\s{0,3}#{1,6}\s+", line):
            cleaned_lines.append("")
            continue
        line = re.sub(r"^\s*(?:[-+*]|\d+[.)])\s+", "", line)
        line = re.sub(r"(\*\*|__|\*|_)", "", line)
        cleaned_lines.append(line.strip())
    return "\n".join(cleaned_lines)


def _sentences(text: str) -> list[str]:
    """Use simple punctuation and newline boundaries for deterministic splitting."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    return [piece.strip() for piece in re.split(r"(?<=[.!?])\s+", normalized) if piece.strip()]


def extract_passages(reference: str) -> list[Passage]:
    """Split a reference into paragraph or list-item passages.

    Paragraphs are sentence-split so returned evidence is focused and a fact in
    one sentence is not accidentally contradicted by an unrelated neighbour.
    """
    cleaned = clean_markdown(reference)
    blocks = [block.strip() for block in re.split(r"\n\s*\n", cleaned) if block.strip()]
    raw_passages: list[str] = []
    for block in blocks:
        sentences = _sentences(block)
        if len(sentences) > 1:
            raw_passages.extend(sentences)
        else:
            raw_passages.append(re.sub(r"\s+", " ", block).strip())
    return [Passage(f"P{index}", text) for index, text in enumerate(raw_passages, start=1)]


def _looks_like_predicate(text: str) -> bool:
    tokens = _raw_tokens(text)
    return any(token in _VERBS or token.endswith(("ed", "ing")) for token in tokens)


def _split_compound(sentence: str) -> list[str]:
    """Split only basic independent factual clauses joined by and/but/semicolon."""
    pieces = re.split(r"\s*(?:;|\b(?:and|but)\b)\s*", sentence, flags=re.IGNORECASE)
    if len(pieces) == 1:
        return [sentence]
    if all(len(_content_tokens(piece)) >= 2 and _looks_like_predicate(piece) for piece in pieces):
        return [piece.strip(" ,;") for piece in pieces if piece.strip(" ,;")]
    return [sentence]


def extract_claims(answer: str) -> list[str]:
    """Extract sentences and safely split simple compound factual statements."""
    claims: list[str] = []
    for sentence in _sentences(clean_markdown(answer)):
        claims.extend(_split_compound(sentence))
    return [claim for claim in claims if _content_tokens(claim)]


def _raw_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower())


def _normalise_token(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_tokens(text: str) -> set[str]:
    return {
        _normalise_token(token)
        for token in _raw_tokens(text)
        if token not in _STOP_WORDS
    }


def _numbers(text: str) -> set[str]:
    """Return numbers excluding four-digit years, handled separately as dates."""
    return {
        value for value in re.findall(r"\b\d+(?:\.\d+)?\b", text)
        if not re.fullmatch(r"(?:19|20)\d{2}", value)
    }


def _date_parts(text: str) -> tuple[set[str], set[str]]:
    tokens = _raw_tokens(text)
    # "may" is both an English uncertainty modal and a month.  Treat it as a
    # month only in a small date-shaped context, so "may launch" is not read
    # as a date conflict.
    months = set(tokens) & (_MONTHS - {"may"})
    if re.search(
        r"\b(?:in|on|during|by|before|after)\s+may\b|\bmay\s+(?:\d{1,2}(?:,)?|\d{4})\b",
        text,
        flags=re.IGNORECASE,
    ):
        months.add("may")
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", text))
    return months, years


def _has_negation(text: str) -> bool:
    tokens = set(_raw_tokens(text))
    return bool(tokens & _NEGATIONS) or "did not" in text.lower() or "does not" in text.lower()


def _status_conflict(claim: str, passage: str) -> tuple[str, str] | None:
    claim_tokens = {_normalise_token(token) for token in _raw_tokens(claim)}
    passage_tokens = {_normalise_token(token) for token in _raw_tokens(passage)}
    for left, right in _OPPOSITES.items():
        if left in claim_tokens and right in passage_tokens:
            return left, right
    return None


def _qualification_gap(claim: str, passage: str) -> str | None:
    """Detect a source's explicit uncertainty being made definite in a claim."""
    claim_modals = set(_raw_tokens(claim)) & _UNCERTAIN_MODALS
    passage_modals = set(_raw_tokens(passage)) & _UNCERTAIN_MODALS
    if passage_modals and not claim_modals:
        return (
            "The reference presents the event as uncertain "
            f"({', '.join(sorted(passage_modals))}), while the claim states it definitively."
        )
    return None


def _relationship_binding_gap(claim: str, passage: str) -> str | None:
    """Detect claim terms that are only covered by combining separate facts.

    Lexical coverage alone is not proof that values belong together.  For
    example, a passage can mention India in an office fact and 50 employees in
    a USA fact.  This deliberately conservative check examines coordinated
    clauses: if no one clause contains every claim term, the combined passage
    cannot fully establish their relationship.
    """
    claim_tokens = _content_tokens(claim)
    passage_tokens = _content_tokens(passage)
    if len(claim_tokens) < 3 or not claim_tokens.issubset(passage_tokens):
        return None

    clauses = [
        clause.strip(" ,;")
        for clause in re.split(r"\s*(?:;|\b(?:and|but)\b)\s*", passage, flags=re.IGNORECASE)
        if clause.strip(" ,;")
    ]
    if len(clauses) < 2:
        return None

    clause_tokens = [_content_tokens(clause) for clause in clauses]
    if any(claim_tokens.issubset(tokens) for tokens in clause_tokens):
        return None
    if sum(bool(claim_tokens & tokens) for tokens in clause_tokens) >= 2:
        return (
            "The reference mentions the claim's terms across separate coordinated facts, "
            "but no individual fact establishes their relationship."
        )
    return None


def _contradiction(claim: str, passage: str) -> str | None:
    """Return a narrow, explainable conflict reason, if one is evident."""
    claim_months, claim_years = _date_parts(claim)
    passage_months, passage_years = _date_parts(passage)
    if claim_years and passage_years and claim_years != passage_years:
        return f"The reference gives year {', '.join(sorted(passage_years))}, not {', '.join(sorted(claim_years))}."
    if claim_months and passage_months and claim_months != passage_months:
        return f"The reference gives month {', '.join(sorted(passage_months))}, not {', '.join(sorted(claim_months))}."

    claim_numbers, passage_numbers = _numbers(claim), _numbers(passage)
    if claim_numbers and passage_numbers and claim_numbers != passage_numbers:
        return f"The reference gives number {', '.join(sorted(passage_numbers))}, not {', '.join(sorted(claim_numbers))}."

    if _has_negation(claim) != _has_negation(passage):
        return "The claim and the reference use conflicting negation."

    opposite = _status_conflict(claim, passage)
    if opposite:
        return f"The claim says '{opposite[0]}', while the reference says '{opposite[1]}'."
    return None


def _score(claim: str, passage: Passage) -> tuple[int, float]:
    claim_tokens = _content_tokens(claim)
    passage_tokens = _content_tokens(passage.text)
    overlap = claim_tokens & passage_tokens
    coverage = len(overlap) / len(claim_tokens) if claim_tokens else 0.0
    return len(overlap), coverage


def _best_passage(claim: str, passages: Iterable[Passage]) -> tuple[Passage | None, int, float]:
    scored = [(_score(claim, passage), passage) for passage in passages]
    if not scored:
        return None, 0, 0.0
    (overlap, coverage), passage = max(scored, key=lambda item: (item[0][0], item[0][1]))
    return passage, overlap, coverage


def check_claim(claim: str, passages: Iterable[Passage]) -> ClaimResult:
    """Classify one claim against reference passages using transparent rules."""
    passage, overlap, coverage = _best_passage(claim, passages)
    if passage is None:
        return ClaimResult(
            claim, UNSUPPORTED, "", "", "The reference contains no passages to support the claim."
        )

    claim_clean = " ".join(_raw_tokens(claim))
    passage_clean = " ".join(_raw_tokens(passage.text))
    if claim_clean and claim_clean in passage_clean:
        return ClaimResult(
            claim, SUPPORTED, passage.text, passage.identifier,
            "The reference passage directly contains the claim.",
        )

    relationship_gap = _relationship_binding_gap(claim, passage.text) if overlap >= 2 else None
    if relationship_gap:
        return ClaimResult(claim, UNCERTAIN, passage.text, passage.identifier, relationship_gap)

    conflict = _contradiction(claim, passage.text) if overlap >= 2 else None
    if conflict:
        return ClaimResult(claim, UNSUPPORTED, passage.text, passage.identifier, conflict)

    qualification_gap = _qualification_gap(claim, passage.text) if overlap >= 2 else None
    if qualification_gap:
        return ClaimResult(claim, UNCERTAIN, passage.text, passage.identifier, qualification_gap)

    # A lexical checker should not call a claim fully grounded when it has
    # unmatched content words.  Extra qualifiers belong in UNCERTAIN instead.
    if overlap >= 2 and coverage >= 1.0:
        return ClaimResult(
            claim, SUPPORTED, passage.text, passage.identifier,
            "The claim's key terms and stated values appear in the reference passage.",
        )
    if overlap >= 2 and coverage >= 0.40:
        return ClaimResult(
            claim, UNCERTAIN, passage.text, passage.identifier,
            "The passage overlaps with the claim but does not establish all of its key facts.",
        )

    return ClaimResult(
        claim, UNSUPPORTED, passage.text, passage.identifier,
        "No reference passage has enough matching key terms to support the claim.",
    )


def check_answer(reference: str, answer: str) -> list[ClaimResult]:
    """Extract claims and return one public verdict for each claim."""
    passages = extract_passages(reference)
    if not passages:
        raise ValueError("Reference input contains no readable passages")
    claims = extract_claims(answer)
    if not claims:
        raise ValueError("Answer input contains no checkable claims")
    return [check_claim(claim, passages) for claim in claims]
