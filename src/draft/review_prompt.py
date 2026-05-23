import json


result_file_path = "out/unified_data/results/generation_results_similar-function_gemini-3-flash-preview.json"
with open(result_file_path, "r") as f:
    results = json.load(f)

for entry in results:
    print(entry["prompt"] + "\n\n\n")
