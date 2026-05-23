import json
import os
from sklearn.model_selection import train_test_split


def extract_definitions(data, repo_name, outlier_set, test_size=0.10, random_state=42):
    entries = []
    all_qualifying_test_entries = []

    for item in data:
        qualifies_for_test = (
            item["type"] == "function"
            and item["visibility"] in ["public", "external", "internal"]
            and len(item["body"]) > 10
            and "tests" in item
            and len(item["tests"]) > 0
            and not item["file"].startswith("test/")
            and not item["file"].endswith(".t.sol")
            and not item["identifier"].startswith("test")
        )

        is_outlier = (repo_name, item["file"]) in outlier_set

        if qualifies_for_test and not is_outlier:
            all_qualifying_test_entries.append(item)
            continue

        if (
            item["type"] == "function"
            and len(item["body"]) > 10
            and not item["file"].startswith("test/")
            and not item["file"].endswith(".t.sol")
            and not item["identifier"].startswith("test")
            and not item["file"].startswith("lib/")
        ):
            entry = {
                "text": item["declaration"],
                "metadata": item,
            }
            entries.append(entry)

    if len(all_qualifying_test_entries) > 0:
        unselected_entries, sampled_test_entries = train_test_split(
            all_qualifying_test_entries,
            test_size=test_size,
            random_state=random_state,
        )

        for item in unselected_entries:
            entry = {
                "text": item["declaration"],
                "metadata": item,
            }
            entries.append(entry)
    else:
        sampled_test_entries = []

    return entries, sampled_test_entries


DATASET_BASE_PATH = "./dataset"
UNIFIED_OUTPUT_DIR = "out/unified_data/"


def process_dataset(dataset_name, outlier_set):
    """Read, extract, and write dataset to output files."""

    dataset_path = f"{DATASET_BASE_PATH}/{dataset_name}.json"

    os.makedirs(UNIFIED_OUTPUT_DIR, exist_ok=True)

    with open(dataset_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    retrieval_data, test_data = extract_definitions(raw_data, dataset_name, outlier_set)

    os.makedirs(f"{UNIFIED_OUTPUT_DIR}/retrieval", exist_ok=True)
    with open(
        f"{UNIFIED_OUTPUT_DIR}/retrieval/retrieval_{dataset_name}.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(retrieval_data, f, ensure_ascii=False, indent=2)

    print(
        f"{dataset_name} extracted {len(retrieval_data)} retrieval entries and {len(test_data)} test entries."
    )

    return test_data


if __name__ == "__main__":
    repos = [
        "art-gobblers",
        "coinbase-smart-wallet",
        "createx",
        "dn404",
        "eigenlayer-contracts",
        "farcaster-contracts",
        "lens-core",
        "openzeppelin-contracts",
        "permit2",
        "prb-math",
        "solmate",
        "thirdweb-contracts",
        "uniswap-v4-core",
        "uniswap-v4-periphery",
        "uniswapx",
        "useful-solidity-patterns",
    ]

    OUTLIERS = [
        {"repo": "art-gobblers", "file": "test/utils/Console.sol"},
    ]

    outlier_set = {(item["repo"], item["file"]) for item in OUTLIERS}

    all_test_entries = []

    for repo in repos:
        test_entries = process_dataset(repo, outlier_set)
        all_test_entries.extend(test_entries)

    with open(
        f"{UNIFIED_OUTPUT_DIR}test_data_unified.json", "w", encoding="utf-8"
    ) as f:
        json.dump(all_test_entries, f, ensure_ascii=False, indent=2)

    print(
        f"\nUnified test data written: {len(all_test_entries)} total test entries in {UNIFIED_OUTPUT_DIR}test_data_unified.json"
    )
