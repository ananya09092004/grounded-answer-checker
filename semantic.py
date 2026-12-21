"""Optional local semantic retrieval and NLI for the grounding checker.

Imports of machine-learning packages are deliberately delayed until semantic
mode is requested.  The deterministic checker remains usable without these
optional dependencies or downloaded model weights.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol, Sequence

from checker import (
    ClaimResult,
    Passage,
    UNCERTAIN,
    UNSUPPORTED,
    SUPPORTED,
    _contradiction,
    _qualification_gap,
    _relationship_binding_gap,
    extract_claims,
    extract_passages,
)


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"


class SemanticModelError(RuntimeError):
    """Raised when optional local semantic dependencies or models are unavailable."""


@dataclass(frozen=True)
class RetrievedEvidence:
    passage: Passage
    score: float


@dataclass(frozen=True)
class NLIResult:
    label: str
    entailment_score: float
    contradiction_score: float
    neutral_score: float


class SemanticGrounder(Protocol):
    """Small interface that keeps semantic checks mockable in unit tests."""

    def retrieve(self, claim: str, passages: Sequence[Passage], top_k: int) -> list[RetrievedEvidence]:
        ...

    def infer_nli(self, claim: str, evidence: str) -> NLIResult:
        ...


class LocalSemanticGrounder:
    """Sentence-Transformer retrieval plus CrossEncoder NLI running locally."""

    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        nli_model: str = DEFAULT_NLI_MODEL,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder, SentenceTransformer
        except ImportError as error:
            raise SemanticModelError(
                "Semantic mode requires the optional dependencies in requirements.txt. "
                "Install them, then rerun with --mode semantic."
            ) from error
        try:
            self._embedder = SentenceTransformer(embedding_model)
            self._nli = CrossEncoder(nli_model)
        except Exception as error:  # Model download/cache/device failures are library-specific.
            raise SemanticModelError(
                "Could not load local semantic models. Check the first-time model download, "
                "available disk space, and Python/PyTorch compatibility."
            ) from error
        self.embedding_model = embedding_model
        self.nli_model = nli_model
        self._indexed_texts: tuple[str, ...] | None = None
        self._passage_embeddings = None

    def retrieve(self, claim: str, passages: Sequence[Passage], top_k: int) -> list[RetrievedEvidence]:
        if not passages:
            return []
        texts = tuple(passage.text for passage in passages)
        if texts != self._indexed_texts:
            self._passage_embeddings = self._embedder.encode(
                list(texts), convert_to_tensor=True, normalize_embeddings=True
            )
            self._indexed_texts = texts
        claim_embedding = self._embedder.encode(
            claim, convert_to_tensor=True, normalize_embeddings=True
        )
        scores = self._passage_embeddings @ claim_embedding
        ranked = sorted(
            zip(passages, (float(value) for value in scores.tolist())),
            key=lambda item: item[1],
            reverse=True,
        )[: max(1, top_k)]
        return [RetrievedEvidence(passage, score) for passage, score in ranked]

    def infer_nli(self, claim: str, evidence: str) -> NLIResult:
        try:
            logits = self._nli.predict([(evidence, claim)])[0]
            labels = self._nli.model.config.id2label
            probabilities = _softmax([float(value) for value in logits])
            normalized = {
                _normalise_nli_label(labels.get(index, str(index))): probability
                for index, probability in enumerate(probabilities)
            }
            if not {"entailment", "contradiction", "neutral"}.issubset(normalized):
                raise SemanticModelError(
                    "The configured NLI model does not expose entailment, contradiction, and neutral labels."
                )
        except SemanticModelError:
            raise
        except Exception as error:
            raise SemanticModelError("Local NLI inference failed.") from error
        label = max(normalized, key=normalized.get)
        return NLIResult(
            label=label,
            entailment_score=normalized["entailment"],
            contradiction_score=normalized["contradiction"],
            neutral_score=normalized["neutral"],
        )


def _normalise_nli_label(label: object) -> str:
    value = str(label).lower().replace("_", " ").replace("-", " ")
    if "entail" in value:
        return "entailment"
    if "contrad" in value:
        return "contradiction"
    if "neutral" in value:
        return "neutral"
    return value


def _softmax(values: list[float]) -> list[float]:
    maximum = max(values)
    scaled = [math.exp(value - maximum) for value in values]
    total = sum(scaled)
    return [value / total for value in scaled]


def check_answer_semantic(
    reference: str,
    answer: str,
    grounder: SemanticGrounder,
    *,
    top_k: int = 3,
    retrieval_threshold: float = 0.30,
    entailment_threshold: float = 0.60,
) -> list[ClaimResult]:
    """Check claims with semantic retrieval and NLI, retaining deterministic safeguards."""
    passages = extract_passages(reference)
    if not passages:
        raise ValueError("Reference input contains no readable passages")
    claims = extract_claims(answer)
    if not claims:
        raise ValueError("Answer input contains no checkable claims")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not 0.0 <= retrieval_threshold <= 1.0 or not 0.0 <= entailment_threshold <= 1.0:
        raise ValueError("Semantic thresholds must be between 0 and 1")

    results: list[ClaimResult] = []
    for claim in claims:
        retrieved = grounder.retrieve(claim, passages, top_k)
        if not retrieved:
            results.append(
                ClaimResult(
                    claim, UNCERTAIN, "", "",
                    "Semantic retrieval returned no evidence passages.", mode="semantic",
                )
            )
            continue
        best = retrieved[0]
        evidence = "\n".join(item.passage.text for item in retrieved)
        evidence_id = ", ".join(item.passage.identifier for item in retrieved)
        nli = grounder.infer_nli(claim, evidence)
        metadata = dict(
            mode="semantic",
            retrieval_score=best.score,
            entailment_score=nli.entailment_score,
            contradiction_score=nli.contradiction_score,
            nli_label=nli.label,
        )

        # Rule checks take precedence over similarity/NLI so high similarity
        # never overrides an explicit mismatch or relationship-binding gap.
        relationship_gap = _relationship_binding_gap(claim, best.passage.text)
        if relationship_gap:
            results.append(ClaimResult(claim, UNCERTAIN, evidence, evidence_id, relationship_gap, **metadata))
        elif (conflict := _contradiction(claim, best.passage.text)):
            results.append(ClaimResult(claim, UNSUPPORTED, evidence, evidence_id, conflict, **metadata))
        elif (gap := _qualification_gap(claim, best.passage.text)):
            results.append(ClaimResult(claim, UNCERTAIN, evidence, evidence_id, gap, **metadata))
        elif best.score < retrieval_threshold:
            results.append(
                ClaimResult(
                    claim, UNCERTAIN, evidence, evidence_id,
                    "No retrieved passage met the configured semantic retrieval threshold.", **metadata,
                )
            )
        elif nli.label == "contradiction":
            results.append(
                ClaimResult(
                    claim, UNSUPPORTED, evidence, evidence_id,
                    "Local NLI predicted contradiction for the retrieved evidence.", **metadata,
                )
            )
        elif nli.label == "entailment" and nli.entailment_score >= entailment_threshold:
            results.append(
                ClaimResult(
                    claim, SUPPORTED, evidence, evidence_id,
                    "Local NLI predicted entailment above the configured threshold.", **metadata,
                )
            )
        else:
            results.append(
                ClaimResult(
                    claim, UNCERTAIN, evidence, evidence_id,
                    "Retrieved evidence is relevant but local NLI did not establish entailment.", **metadata,
                )
            )
    return results
