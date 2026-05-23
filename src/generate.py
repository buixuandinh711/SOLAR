import json
import argparse
import os
import dotenv
from concurrent.futures import ThreadPoolExecutor

dotenv.load_dotenv()

from signatures import (
    function_body_generator_prompt,
    in_file_function_body_generator_prompt,
    list_state_body_generator_prompt,
    list_state_only_body_generator_prompt,
    oracle_function_body_generator_prompt,
    oracle_similar_function_body_generator_prompt,
    similar_function_body_generator_prompt,
)
from api_manager import LlmApiManager
from utils.misc import get_oracle_retrieval_results, get_related_types
from utils.save_progress import (
    clear_progress,
    save_progress,
    load_progress,
    get_file_hash,
    save_result,
    load_existing_results,
    normalize_model_name,
)

from retrieve.infile_retrieve import search as similar_function_dense_search
from retrieve.infile_sparse_retrieve import search as similar_function_sparse_search
from retrieve.hybrid_retrieve import search as similar_function_hybrid_search


SIMILAR_FUNCTION_TOP_K = 3
SIMILAR_FUNCTION_MIN_SCORE = 0.5


def get_batch_size() -> int:
    batch_size = os.getenv("BATCH_SIZE", "1")
    try:
        batch_size_value = int(batch_size)
    except ValueError as exc:
        raise ValueError("BATCH_SIZE must be an integer") from exc

    if batch_size_value < 1:
        raise ValueError("BATCH_SIZE must be at least 1")

    return batch_size_value


def get_similar_functions_dense(entry: dict) -> list[dict]:
    similar_functions = similar_function_dense_search(
        entry, SIMILAR_FUNCTION_TOP_K, SIMILAR_FUNCTION_MIN_SCORE
    )
    return [func["metadata"] for func in similar_functions]


def get_similar_functions_sparse(entry: dict) -> list[dict]:
    similar_functions = similar_function_sparse_search(
        entry, SIMILAR_FUNCTION_TOP_K, SIMILAR_FUNCTION_MIN_SCORE
    )
    return [func["metadata"] for func in similar_functions]


def get_similar_functions_hybrid(entry: dict) -> list[dict]:
    similar_functions = similar_function_hybrid_search(
        entry, SIMILAR_FUNCTION_TOP_K, SIMILAR_FUNCTION_MIN_SCORE
    )
    return [func["metadata"] for func in similar_functions]


def generate_function_bodies(
    api_manager,
    method,
    entry,
    retrieval_results,
    num_generations,
    batch_size,
):
    repo = entry["repo"]
    file = entry["file"]
    contract = entry["contract"]
    declaration = entry["declaration"]
    predictions = []
    prompt = None

    if method == "in-file":
        prompt = in_file_function_body_generator_prompt(
            repo=repo,
            file=file,
            contract=contract,
            function_declaration=declaration,
            in_file_context=retrieval_results["in_file_context"],
        )
    elif method == "oracle":
        prompt = oracle_function_body_generator_prompt(
            repo=repo,
            file=file,
            contract=contract,
            function_declaration=declaration,
            used_states=retrieval_results["stateVariable"],
            used_functions=retrieval_results["function"],
            used_modifiers=retrieval_results["modifier"],
            used_events=retrieval_results["event"],
            used_structs=retrieval_results["struct"],
            used_enums=retrieval_results["enum"],
            used_errors=retrieval_results["error"],
            used_contracts=retrieval_results["contract"],
            used_interfaces=retrieval_results["interface"],
            used_libraries=retrieval_results["library"],
        )
    elif method == "similar-function":
        prompt = similar_function_body_generator_prompt(
            repo=repo,
            file=file,
            contract=contract,
            function_declaration=declaration,
            similar_functions=retrieval_results["similar_function"],
        )
    elif method == "oracle-similar-function":
        prompt = oracle_similar_function_body_generator_prompt(
            repo=repo,
            file=file,
            contract=contract,
            function_declaration=declaration,
            used_states=retrieval_results["stateVariable"],
            used_functions=retrieval_results["function"],
            used_modifiers=retrieval_results["modifier"],
            used_events=retrieval_results["event"],
            used_structs=retrieval_results["struct"],
            used_enums=retrieval_results["enum"],
            used_errors=retrieval_results["error"],
            used_contracts=retrieval_results["contract"],
            used_interfaces=retrieval_results["interface"],
            used_libraries=retrieval_results["library"],
            similar_functions=retrieval_results["similar_function"],
        )
    elif (
        method == "list-state"
        or method == "list-state-sparse"
        or method == "list-state-hybrid"
    ):
        prompt = list_state_body_generator_prompt(
            repo=repo,
            file=file,
            contract=contract,
            function_declaration=declaration,
            similar_functions=retrieval_results["similar_function"],
            used_states=retrieval_results["stateVariable"],
            used_events=retrieval_results["event"],
            used_errors=retrieval_results["error"],
            used_structs=retrieval_results["struct"],
            used_enums=retrieval_results["enum"],
            used_contracts=retrieval_results["contract"],
            used_interfaces=retrieval_results["interface"],
        )

    elif (
        method == "list-state-only"
    ):
        prompt = list_state_only_body_generator_prompt(
            repo=repo,
            file=file,
            contract=contract,
            function_declaration=declaration,
            used_states=retrieval_results["stateVariable"],
            used_events=retrieval_results["event"],
            used_errors=retrieval_results["error"],
            used_structs=retrieval_results["struct"],
            used_enums=retrieval_results["enum"],
            used_contracts=retrieval_results["contract"],
            used_interfaces=retrieval_results["interface"],
        )


    else:
        prompt = function_body_generator_prompt(
            repo=repo,
            file=file,
            contract=contract,
            function_declaration=declaration,
        )

    for start in range(0, num_generations, batch_size):
        current_batch_size = min(batch_size, num_generations - start)
        with ThreadPoolExecutor(max_workers=current_batch_size) as executor:
            batch_predictions = list(
                executor.map(
                    lambda _: api_manager.generate_function_body(prompt),
                    range(current_batch_size),
                )
            )
        predictions.extend(batch_predictions)

    return predictions, prompt


def generate_and_store(
    api_manager,
    method,
    model,
    num_generations,
    batch_size,
    clear_existing_progress=False,
):
    test_data_file = "out/unified_data/test_data_unified.json"

    with open(test_data_file, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    test_hash = get_file_hash(test_data_file)

    if clear_existing_progress:
        clear_progress(method, model, test_hash)
        print("Cleared previous progress and temporary results for this run")

    start_from = load_progress(method, model, test_data_file, test_hash)

    if start_from > 0:
        print(f"Resuming from entry {start_from + 1}")
        results = load_existing_results(method, model, test_data_file, test_hash)
    else:
        results = []

    for i, entry in enumerate(test_data[start_from:], start_from + 1):
        retrieval_results = None
        if method == "in-file":
            file_path = f"{entry['repo']}/{entry['file']}"
            with open(file_path, "r") as f:
                source = f.readlines()
            context = "".join(source[max(0, entry["from"] - 200) : entry["from"]])
            retrieval_results = {"in_file_context": context}
        elif method == "oracle":
            retrieval_results = get_oracle_retrieval_results(entry)

        elif method == "oracle-similar-function":
            retrieval_results = get_oracle_retrieval_results(entry)
            retrieval_results["similar_function"] = get_similar_functions_dense(entry)

        elif method == "similar-function":
            retrieval_results = {}
            retrieval_results["similar_function"] = get_similar_functions_dense(entry)

        elif (
            method == "list-state"
            or method == "list-state-sparse"
            or method == "list-state-hybrid"
            or method == "list-state-only"
        ):
            retrieval_results = {}
            if method == "list-state":
                retrieval_results["similar_function"] = get_similar_functions_dense(
                    entry
                )
            elif method == "list-state-sparse":
                retrieval_results["similar_function"] = get_similar_functions_sparse(
                    entry
                )
            elif method == "list-state-hybrid":
                retrieval_results["similar_function"] = get_similar_functions_hybrid(
                    entry
                )

            repo = entry["repo"].split("/")[-1]
            file_path = f"dataset/{repo}.json"
            with open(file_path, "r") as f:
                dataset: list[dict] = json.load(f)

            entry_contract = next(
                (
                    e
                    for e in dataset
                    if e["type"] in ["contract", "interface", "library"]
                    and e["file"] == entry["file"]
                    and e["identifier"] == entry["contract"]
                ),
                None,
            )

            if not entry_contract and entry["contract"] != "":
                raise ValueError(
                    f"Unable to find contract {entry['contract']} in {repo} dataset"
                )

            if entry["contract"] != "":
                parent_contracts = [
                    c
                    for c in entry_contract["inheritance"]
                    if entry_contract["identifier"] in c["name"]
                ]
            else:
                parent_contracts = []

            contract_elements = [
                e
                for e in dataset
                if (e["file"] == entry["file"] and e["contract"] == entry["contract"])
                or any(
                    contract["file"] == e["file"] and contract["name"] == e["contract"]
                    for contract in parent_contracts
                )
            ]

            retrieval_results["stateVariable"] = [
                e for e in contract_elements if e["type"] == "stateVariable"
            ]
            retrieval_results["event"] = [
                e for e in contract_elements if e["type"] == "event"
            ]
            errors = [e for e in contract_elements if e["type"] == "error"]
            retrieval_results["error"] = errors

            retrieval_results["struct"] = get_related_types(
                retrieval_results, entry, "struct"
            )
            retrieval_results["enum"] = get_related_types(
                retrieval_results, entry, "enum"
            )
            retrieval_results["contract"] = get_related_types(
                retrieval_results, entry, "contract"
            )
            retrieval_results["interface"] = get_related_types(
                retrieval_results, entry, "interface"
            )

        else:
            retrieval_results = None

        predicted_bodies, prompt = generate_function_bodies(
            api_manager,
            method,
            entry,
            retrieval_results,
            num_generations,
            batch_size,
        )

        print(f"Entry {i}/{len(test_data)}: {entry['signature'].strip()}")

        result = {
            **entry,
            "predicted_bodies": predicted_bodies,
            "prompt": prompt,
        }

        results.append(result)

        save_result(result, method, model, test_data_file, test_hash)
        save_progress(
            i,
            len(test_data),
            method,
            model,
            test_data_file,
            test_hash,
        )

    os.makedirs("out/unified_data/results", exist_ok=True)
    model_normalized = normalize_model_name(model)
    output_file = (
        f"out/unified_data/results/generation_results_{method}_{model_normalized}.json"
    )

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Results saved to {output_file} ({len(results)} entries)")
    print(f"Temporary files saved in temp")


def main():
    parser = argparse.ArgumentParser(description="Generate Solidity function bodies")
    parser.add_argument(
        "--method",
        choices=[
            "zero-shot",
            "in-file",
            "oracle",
            "similar-function",
            "oracle-similar-function",
            "list-state",
            "list-state-sparse",
            "list-state-hybrid",
            "list-state-only",
        ],
        default="zero-shot",
        help="Choose generation method: zero-shot, in-file, oracle, similar-function, oracle-similar-function, list-state, or list-state-sparse. Default: zero-shot",
    )
    parser.add_argument(
        "--config",
        default="config/api_keys.json",
        help="Path to API keys configuration file",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model name to use (must be listed in supported_models in the API keys config file)",
    )
    parser.add_argument(
        "-n",
        "--num-generations",
        type=int,
        default=1,
        help="Number of function body generations per entry (default: 1)",
    )
    parser.add_argument(
        "--clear-progress",
        action="store_true",
        help="Delete saved progress/temp results for this method+model and start from scratch",
    )
    args = parser.parse_args()

    method = args.method
    model = args.model

    print(f"Generation method: {method}")
    print(f"Used model: {model}")
    print(f"Number of generations per entry: {args.num_generations}")
    batch_size = get_batch_size()
    print(f"Batch size from .env: {batch_size}")
    print(f"Clear previous progress: {args.clear_progress}")

    api_manager = LlmApiManager(args.config, model=model)

    generate_and_store(
        api_manager,
        method,
        model,
        args.num_generations,
        batch_size,
        args.clear_progress,
    )


if __name__ == "__main__":
    main()
