import json
from collections import Counter


file1 = "out/unified_data/evaluation/generation_results_list-state_openai-gpt-5.1-codex-mini.json"

with open(file1, "r", encoding="utf-8") as file_handle:
    file1 = json.load(file_handle)


def collect_files(value, files):
    if isinstance(value, dict):
        file_path = value.get("file")
        if file_path:
            files.add(file_path)

        for nested_value in value.values():
            collect_files(nested_value, files)
    elif isinstance(value, list):
        for item in value:
            collect_files(item, files)


def count_sample_files(sample):
    files = set()
    collect_files(sample.get("member", {}), files)
    collect_files(sample.get("signatureElements", {}), files)
    return len(files)


sample_count_by_unique_files = Counter()

for sample in file1:
    sample_file_count = count_sample_files(sample)

    if sample_file_count == 0:
        print(sample["signature"])

    sample_count_by_unique_files[sample_file_count] += 1

print("Samples per unique-file count:")
for unique_file_count in sorted(sample_count_by_unique_files):
    print(f"{unique_file_count}: {sample_count_by_unique_files[unique_file_count]}")
