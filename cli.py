"""Command-line interface for the grounded answer checker."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from checker import check_answer, read_input


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check answer claims against a plain-text or Markdown reference."
    )
    parser.add_argument("--reference", required=True, help="Reference .txt, .md, or .markdown file")
    parser.add_argument("--answer", required=True, help="Answer .txt, .md, or .markdown file")
    parser.add_argument(
        "--format", choices=("text", "json"), default="text", help="Output format (default: text)"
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
        results = check_answer(reference, answer)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.format == "json":
        print(json.dumps([result.to_dict() for result in results], indent=2))
    else:
        print(format_text(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
