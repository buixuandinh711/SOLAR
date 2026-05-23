#!/usr/bin/env python3
"""Count prompt tokens for each entry in a generation results file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import tiktoken


FIXED_MODEL = "openai/gpt-oss-120b"
DEFAULT_ENCODING_FALLBACK = "o200k_base"
lDEFAULT_OUTPUT_DIR = Path("temp/token_count")


def load_results(results_path: Path) -> list[dict[str, Any]]:
    with results_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Results file must contain a JSON list of entries")

    return data


def get_encoding():
    normalized_model = FIXED_MODEL.split("/")[-1]

    try:
        return tiktoken.encoding_for_model(normalized_model)
    except KeyError:
        return tiktoken.get_encoding(DEFAULT_ENCODING_FALLBACK)


def count_prompt_tokens(entry: dict[str, Any], encoding) -> int:
    prompt = entry.get("prompt") or ""
    return len(encoding.encode(prompt))


def build_entry_label(entry: dict[str, Any], index: int) -> str:
    repo = entry.get("repo", "unknown-repo")
    contract = entry.get("contract", "unknown-contract")
    identifier = entry.get("identifier", "unknown-identifier")
    return f"{index:04d} | {repo} | {contract}.{identifier}"


def collect_prompt_token_rows(
    entries: list[dict[str, Any]], encoding
) -> tuple[list[dict[str, Any]], int]:
    output_rows = []
    total_tokens = 0

    for index, entry in enumerate(entries, start=1):
        token_count = count_prompt_tokens(entry, encoding)
        total_tokens += token_count

        row = {
            "index": index,
            "repo": entry.get("repo"),
            "file": entry.get("file"),
            "contract": entry.get("contract"),
            "identifier": entry.get("identifier"),
            "prompt_token_count": token_count,
        }
        output_rows.append(row)

    return output_rows, total_tokens


def count_tokens_for_results_file(results_path: Path) -> dict[str, Any]:
    entries = load_results(results_path)
    encoding = get_encoding()
    rows, total_tokens = collect_prompt_token_rows(entries, encoding)

    return {
        "results_path": str(results_path),
        "model": FIXED_MODEL,
        "encoding": encoding.name,
        "total_entries": len(entries),
        "total_prompt_tokens": total_tokens,
        "average_prompt_tokens": (total_tokens / len(entries)) if entries else 0,
        "entries": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count prompt tokens for each entry in a generation results file"
    )
    parser.add_argument(
        "results_path",
        help="Path to a generation results JSON file",
    )
    parser.add_argument(
        "--output",
        help="Optional path to write per-entry token counts as JSON",
    )
    args = parser.parse_args()

    results_path = Path(args.results_path)
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    report = count_tokens_for_results_file(results_path)

    print(f"Results file: {results_path}")
    print(f"Tokenizer model: {report['model']}")
    print(f"Encoding used: {report['encoding']}")
    print()

    entries = load_results(results_path)
    for row, entry in zip(report["entries"], entries):
        print(
            f"{build_entry_label(entry, row['index'])} -> {row['prompt_token_count']} tokens"
        )

    print()
    print(f"Entries processed: {report['total_entries']}")
    print(f"Total prompt tokens: {report['total_prompt_tokens']}")
    print(
        f"Average prompt tokens: {report['average_prompt_tokens']:.2f}"
    )

    if args.output:
        output_path = Path(args.output)
    else:
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = DEFAULT_OUTPUT_DIR / f"{results_path.stem}_prompt_tokens.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print(f"Token counts saved to: {output_path}")


if __name__ == "__main__":
    main()