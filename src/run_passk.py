import json
import subprocess
import re
import math
from typing import List
import os
from datetime import datetime

from utils.save_progress_run_passk import (
    normalize_model_name,
    get_content_hash,
    get_progress_file_path,
    load_or_init_state,
    save_state,
)
from draft.count_used_elements import count_used_elements
from draft.count_files import count_sample_files


def run_forge_test(sample, predicted_body, model=None):

    file_path = f"{sample['repo']}/{sample['file']}"
    print(file_path)

    with open(file_path, "r") as f:
        source = f.readlines()

    predicted_body = predicted_body.strip()
    if not (predicted_body.startswith("{")):
        predicted_body = "\n{\n" + predicted_body + "\n}\n"

    updated_source = "".join(
        source[: sample["from"]]
        + [sample["declaration"]]
        + [predicted_body]
        + source[sample["end"] :]
    )

    try:
        with open(file_path, "w") as f:
            f.write(updated_source)

        match_tests = "|".join(
            [re.escape(test_signature) for test_signature in sample["tests"]]
        )

        test_process = subprocess.run(
            [
                "forge",
                "test",
                "--color",
                "never",
                "--suppress-successful-traces",
                "--skip",
                "script",
                "--threads",
                "0",
                "--fail-fast",
                "--dynamic-test-linking",
                "--match-test",
                f"{match_tests}",
            ],
            capture_output=True,
            cwd=sample["repo"],
            timeout=900,
        )

        captured_stdout = test_process.stdout.decode()

        logs = (
            file_path
            + "\n"
            + sample["signature"]
            + "\n"
            + (f"Model: {model}\n" if model else "")
            + captured_stdout
            + "\n"
            + "=" * 20
            + "\n"
        )

        with open("temp/forge_test_log.txt", "a") as log_file:
            log_file.write(logs)

        if test_process.returncode == 1:
            if "Compiler run failed:" in captured_stdout:
                with open("temp/compile_failed.txt", "a") as log_file:
                    log_file.write(logs)
                return False, False, captured_stdout

            return True, False, captured_stdout

        return True, True, captured_stdout
    finally:
        print("Restored backed up file")
        with open(file_path, "w") as f:
            f.writelines(source)


def calculate_pass_at_k(n: List[int], c: List[int], k: int) -> float:
    assert len(n) == len(c), "n and c must have the same length"
    total = 0.0
    N = len(n)
    for n_i, c_i in zip(n, c):
        if n_i < k or c_i == 0:
            total += 0.0
        else:
            total += 1.0 - math.comb(n_i - c_i, k) / math.comb(n_i, k)

    return total / N if N > 0 else 0.0


def evaluate_generation_results(
    generation_results,
    total_samples,
    k,
    method,
    model,
    input_file,
    input_hash,
):
    progress_file = get_progress_file_path(method, model, total_samples, input_hash)
    state = load_or_init_state(
        method,
        model,
        total_samples,
        input_file,
        input_hash,
        generation_results,
    )

    n: List[int] = []
    c: List[int] = []
    compile_c: List[int] = []

    for i, sample in enumerate(generation_results):
        predicted_bodies = sample["predicted_bodies"][:total_samples]

        total_predictions = len(predicted_bodies)
        sample_state = state["samples"][i]
        cached_results = sample_state.get("results", [])[:total_predictions]
        sample["results"] = cached_results

        successful_predictions = sum(1 for r in sample["results"] if r.get("passed"))
        successful_compilations = sum(1 for r in sample["results"] if r.get("compiled"))

        if len(sample["results"]) > 0:
            print(
                f"Resuming sample {i}: reused {len(sample['results'])}/{total_predictions} cached predictions"
            )

        for j in range(len(sample["results"]), total_predictions):
            predicted_body = predicted_bodies[j]
            compile_succeeded, test_passed, output = run_forge_test(
                sample, predicted_body, model
            )
            print(
                f"Result for sample {i}, prediction {j+1}/{total_predictions}: compile={compile_succeeded}, test={test_passed}"
            )

            sample["results"].append(
                {"compiled": compile_succeeded, "passed": test_passed, "output": output}
            )
            sample_state["results"] = sample["results"]
            save_state(state, progress_file, total_samples)

            if compile_succeeded:
                successful_compilations += 1
            if test_passed:
                successful_predictions += 1

        print(f"Sample {i}: {successful_predictions}/{total_predictions} passed tests")
        print(f"Sample {i}: {successful_compilations}/{total_predictions} compiled")
        print("=" * 20)

        # if count_sample_files(sample) != 3:
        #     continue

        n.append(total_predictions)
        c.append(successful_predictions)
        compile_c.append(successful_compilations)

    print("Number of satisfied samples:", len(n))

    pass_at_k = calculate_pass_at_k(n, c, k)
    compile_at_k = calculate_pass_at_k(n, compile_c, k)
    save_state(state, progress_file, total_samples)

    return pass_at_k, compile_at_k


def get_body_loc(sample):
    body = sample.get("body")
    loc = len(body.splitlines())
    return loc


def main():

    methods = [
        # "zero-shot",
        "in-file",
        "similar-function",
        "list-state",
        "oracle-similar-function",
        # "oracle",
    ]
    models = [
        "openai/gpt-oss-120b",
        "deepseek/deepseek-v3.2",
        "qwen/qwen3-coder-next",
        "gemini-3-flash-preview",
        "openai/gpt-5.1-codex-mini"
    ]
    total_samples = 1
    k = 1

    for model in models:
        for method in methods:
            model_normalized = normalize_model_name(model)
            input_file = f"out/unified_data/results/generation_results_{method}_{model_normalized}.json"

            print(f"==================Start evaluation==============")
            print(f"Method: {method}")
            print(f"Model: {model}")
            print(f"Total samples: {total_samples}")
            print(f"k: {k}")

            with open(
                input_file,
                "r",
                encoding="utf-8",
            ) as f:
                raw_input_content = f.read()

            generation_results = json.loads(raw_input_content)
            input_hash = get_content_hash(raw_input_content)

            pass_at_k, compile_at_k = evaluate_generation_results(
                generation_results,
                total_samples,
                k,
                method,
                model,
                input_file,
                input_hash,
            )

            print(f"Method: {method}")
            print(f"Model: {model}")
            print(f"Total samples: {total_samples}")
            print(f"Pass@{k}: {pass_at_k}")
            print(f"Compile@{k}: {compile_at_k}")

            os.makedirs("temp", exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open("temp/passk_result.txt", "a") as f:
                f.write(f"Timestamp: {timestamp}\n")
                f.write(f"Method: {method}\n")
                f.write(f"Model: {model}\n")
                f.write(f"Total samples: {total_samples}\n")
                f.write(f"Pass@{k}: {pass_at_k}\n")
                f.write(f"Compile@{k}: {compile_at_k}\n")
                f.write("=" * 20 + "\n")

            output_file = f"out/unified_data/evaluation/generation_results_{method}_{model_normalized}.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(generation_results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
