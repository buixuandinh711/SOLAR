#!/usr/bin/env python3
"""Compare prompt token lengths between two generation results files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from count_prompt_tokens import (
    DEFAULT_OUTPUT_DIR,
    FIXED_MODEL,
    collect_prompt_token_rows,
    get_encoding,
    load_results,
)


def compare_reports(file_a: Path, file_b: Path) -> dict[str, Any]:
    entries_a = load_results(file_a)
    entries_b = load_results(file_b)
    encoding = get_encoding()

    rows_a, total_a = collect_prompt_token_rows(entries_a, encoding)
    rows_b, total_b = collect_prompt_token_rows(entries_b, encoding)

    paired_count = min(len(rows_a), len(rows_b))
    per_entry_diffs = []

    for i in range(paired_count):
        a = rows_a[i]
        b = rows_b[i]

        tokens_a = a["prompt_token_count"]
        tokens_b = b["prompt_token_count"]
        token_diff = tokens_b - tokens_a

        percent_diff = None
        if tokens_a > 0:
            percent_diff = (token_diff / tokens_a) * 100

        per_entry_diffs.append(
            {
                "index": i + 1,
                "repo_a": a.get("repo"),
                "repo_b": b.get("repo"),
                "contract_a": a.get("contract"),
                "contract_b": b.get("contract"),
                "identifier_a": a.get("identifier"),
                "identifier_b": b.get("identifier"),
                "tokens_a": tokens_a,
                "tokens_b": tokens_b,
                "token_difference_b_minus_a": token_diff,
                "percent_difference_b_minus_a": percent_diff,
            }
        )

    sum_percent_diff = None
    if total_a > 0:
        sum_percent_diff = ((total_b - total_a) / total_a) * 100

    valid_entry_percents = [
        item["percent_difference_b_minus_a"]
        for item in per_entry_diffs
        if item["percent_difference_b_minus_a"] is not None
    ]
    avg_entry_percent_diff = (
        sum(valid_entry_percents) / len(valid_entry_percents)
        if valid_entry_percents
        else None
    )

    return {
        "model": FIXED_MODEL,
        "encoding": encoding.name,
        "file_a": str(file_a),
        "file_b": str(file_b),
        "entries_file_a": len(rows_a),
        "entries_file_b": len(rows_b),
        "paired_entries_used": paired_count,
        "method_1_sum_then_percent": {
            "total_tokens_a": total_a,
            "total_tokens_b": total_b,
            "token_difference_b_minus_a": total_b - total_a,
            "percent_difference_b_minus_a": sum_percent_diff,
        },
        "method_2_avg_of_entry_percents": {
            "entries_with_valid_percent": len(valid_entry_percents),
            "entries_skipped_zero_baseline": paired_count - len(valid_entry_percents),
            "average_percent_difference_b_minus_a": avg_entry_percent_diff,
        },
        "per_entry": per_entry_diffs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare prompt token lengths for two results files using two methods: "
            "(1) sum totals then compute percent, "
            "(2) compute percent per entry then average."
        )
    )
    parser.add_argument("results_file_a", help="First results JSON path (baseline A)")
    parser.add_argument("results_file_b", help="Second results JSON path (compare B)")
    parser.add_argument("--output", help="Optional output JSON path")
    args = parser.parse_args()

    file_a = Path(args.results_file_a)
    file_b = Path(args.results_file_b)

    if not file_a.exists():
        raise FileNotFoundError(f"Results file not found: {file_a}")
    if not file_b.exists():
        raise FileNotFoundError(f"Results file not found: {file_b}")

    report = compare_reports(file_a, file_b)

    print(f"Tokenizer model: {report['model']}")
    print(f"Encoding used: {report['encoding']}")
    print(f"File A: {report['file_a']}")
    print(f"File B: {report['file_b']}")
    print()

    method_1 = report["method_1_sum_then_percent"]
    method_2 = report["method_2_avg_of_entry_percents"]

    print("Method 1 (sum all entries, then percent):")
    print(f"  Total tokens A: {method_1['total_tokens_a']}")
    print(f"  Total tokens B: {method_1['total_tokens_b']}")
    print(f"  B - A tokens: {method_1['token_difference_b_minus_a']}")
    print(
        "  Percent (B - A) / A: "
        + (
            f"{method_1['percent_difference_b_minus_a']:.4f}%"
            if method_1["percent_difference_b_minus_a"] is not None
            else "N/A (A total is 0)"
        )
    )
    print()

    print("Method 2 (percent per entry, then average):")
    print(f"  Paired entries used: {report['paired_entries_used']}")
    print(f"  Valid entry percents: {method_2['entries_with_valid_percent']}")
    print(f"  Skipped (A entry = 0): {method_2['entries_skipped_zero_baseline']}")
    print(
        "  Average percent (B - A) / A: "
        + (
            f"{method_2['average_percent_difference_b_minus_a']:.4f}%"
            if method_2["average_percent_difference_b_minus_a"] is not None
            else "N/A"
        )
    )

    if args.output:
        output_path = Path(args.output)
    else:
        DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = (
            DEFAULT_OUTPUT_DIR
            / f"compare_{file_a.stem}_vs_{file_b.stem}.json"
        )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print()
    print(f"Comparison report saved to: {output_path}")


if __name__ == "__main__":
    main()
