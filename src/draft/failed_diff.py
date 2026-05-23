import json


file1 = "out/unified_data/evaluation/generation_results_list-state_openai-gpt-5.1-codex-mini.json"
file2 = "out/unified_data/evaluation/generation_results_oracle-similar-function_openai-gpt-5.1-codex-mini.json"

with open(file1, "r", encoding="utf-8") as file_handle:
    file1 = json.load(file_handle)
with open(file2, "r", encoding="utf-8") as file_handle:
    file2 = json.load(file_handle)

for i in range(len(file1)):
    result1 = file1[i]["results"]
    result2 = file2[i]["results"]

    is_all_failed = all([not r["passed"] for r in result1])
    is_any_passed = any([r["passed"] for r in result2])

    if is_all_failed and is_any_passed:
        print(i + 1, file1[i]["signature"])
