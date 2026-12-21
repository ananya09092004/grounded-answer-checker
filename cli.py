"""Command-line interface for the grounded answer checker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from checker import check_answer, read_input
from semantic import DEFAULT_EMBEDDING_MODEL, DEFAULT_NLI_MODEL, LocalSemanticGrounder, SemanticModelError, check_answer_semantic


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check answer claims against a plain-text or Markdown reference."
    )
    parser.add_argument("--reference", required=True, help="Reference .txt, .md, or .markdown file")
    parser.add_argument("--answer", required=True, help="Answer .txt, .md, or .markdown file")
    parser.add_argument(
        "--format", choices=("text", "json"), default="text", help="Output format (default: text)"
    )
    parser.add_argument(
        "--mode", choices=("fallback", "semantic"), default="fallback",
        help="Checking mode (default: fallback; semantic loads local models)",
    )
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="Local Sentence-Transformer model")
    parser.add_argument("--nli-model", default=DEFAULT_NLI_MODEL, help="Local CrossEncoder NLI model")
    parser.add_argument("--top-k", type=int, default=3, help="Semantic passages to retrieve (default: 3)")
    parser.add_argument(
        "--retrieval-threshold", type=float, default=0.30,
        help="Minimum semantic retrieval similarity (default: 0.30)",
    )
    parser.add_argument(
        "--entailment-threshold", type=float, default=0.60,
        help="Minimum raw NLI entailment score (default: 0.60)",
    )
    return parser


def format_text(results: list) -> str:
    blocks: list[str] = []
    for index, result in enumerate(results, start=1):
        blocks.append(
            "\n".join(
                [
                    f"Claim {index}: {result.claim}",
                    f"Verdict: {result.verdict}",
                    f"Mode: {result.mode}",
                    f"Evidence ({result.evidence_id or 'none'}): {result.evidence or 'No reference passage available.'}",
                    f"Reason: {result.reason}",
                ]
            )
        )
    return "\n\n".join(blocks)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        reference = read_input(Path(args.reference))
        answer = read_input(Path(args.answer))
        if args.mode == "semantic":
            grounder = LocalSemanticGrounder(args.embedding_model, args.nli_model)
            results = check_answer_semantic(
                reference, answer, grounder, top_k=args.top_k,
                retrieval_threshold=args.retrieval_threshold,
                entailment_threshold=args.entailment_threshold,
            )
        else:
            results = check_answer(reference, answer)
    except (OSError, ValueError, SemanticModelError) as error:
        parser.error(str(error))

    if args.format == "json":
        print(json.dumps([result.to_dict() for result in results], indent=2))
    else:
        print(format_text(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
