import json
from pathlib import Path


model = "openai/gpt-5.1-codex-mini"
model_normalized = model.replace("/", "-").replace(":", "-")


methods = [
    # "zero-shot",
    "in-file",
    "similar-function",
    "list-state",
    "oracle-similar-function",
    # "oracle",
]


def load_results(method: str) -> list[dict]:
    input_file = Path("out/unified_data/evaluation") / f"generation_results_{method}_{model_normalized}.json"

    with input_file.open("r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def sample_failed(sample: dict) -> bool:
    return all(not result["compiled"] for result in sample["results"])


def format_sample(sample: dict) -> str:
    lines = [
        f"index: {sample['index']}",
        f"repo: {sample['repo']}",
        f"file: {sample['file']}",
        f"contract: {sample['contract']}",
        f"signature: {sample['signature']}",
        "methods:",
    ]

    for method, method_data in sample["methods"].items():
        lines.append(f"  - {method}:")
        for result_index, result in enumerate(method_data["results"], start=1):
            output = result.get("output", "").rstrip()
            if not output:
                continue

            lines.append(f"    output #{result_index}:")
            lines.extend(f"      {line}" for line in output.splitlines())

    return "\n".join(lines)


method_results = {method: load_results(method) for method in methods}
base_results = method_results[methods[0]]

sample_count = len(base_results)
for method, results in method_results.items():
    if len(results) != sample_count:
        raise ValueError(f"Sample count mismatch for {method}: expected {sample_count}, got {len(results)}")

failed_samples = []
for index in range(sample_count):
    samples_at_index = {method: results[index] for method, results in method_results.items()}

    if not all(sample_failed(sample) for sample in samples_at_index.values()):
        continue

    base_sample = samples_at_index[methods[0]]
    failed_samples.append(
        {
            "index": index,
            "repo": base_sample["repo"],
            "file": base_sample["file"],
            "contract": base_sample["contract"],
            "signature": base_sample["signature"],
            "methods": {
                method: {
                    "results": sample["results"],
                }
                for method, sample in samples_at_index.items()
            },
        }
    )

output_dir = Path("temp")
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / f"failed_samples_all_methods_{model_normalized}.txt"
with output_file.open("w", encoding="utf-8") as file_handle:
    for sample in failed_samples:
        file_handle.write(format_sample(sample))
        file_handle.write("\n\n" + "=" * 80 + "\n\n")

print(f"Saved {len(failed_samples)} samples to {output_file}")