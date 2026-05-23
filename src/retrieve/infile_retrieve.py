import json
import os
import torch
from sentence_transformers import SentenceTransformer, util
from collections import defaultdict

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Load model ONCE globally - reuse for all contracts
_model = None
global_embedding_cache = {}  # Only cache embeddings, not models


os.makedirs("out/unified_data/embedding/", exist_ok=True)


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L12-v2", device=device)
    return _model


def load_or_create_index(repo: str, file: str, contract: str, signature: str):
    global global_embedding_cache

    embedding_input_path = f"dataset/{repo}.json"
    embedding_output_path = f"out/unified_data/embedding/embedding_{repo}_{file.replace("/", "-")}_{contract}_{signature}.pt"

    if embedding_output_path in global_embedding_cache:
        return get_model(), global_embedding_cache[embedding_output_path]

    model = get_model()

    if not os.path.exists(embedding_output_path):

        with open(embedding_input_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        entry_contract = next(
            (
                e
                for e in dataset
                if e["type"] in ["contract", "interface", "library"]
                and e["file"] == file
                and e["identifier"] == contract
            ),
            None,
        )

        if not entry_contract and contract != "":
            raise ValueError(f"Unable to find contract {contract} in {repo} dataset")

        if contract != "":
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
            if (
                e["file"] == file
                and e["contract"] == contract
                and not (e["type"] == "function" and e["signature"] == signature)
            )
            or any(
                contract["file"] == e["file"] and contract["name"] == e["contract"]
                for contract in parent_contracts
            )
        ]

        contract_functions = [e for e in contract_elements if e["type"] == "function"]

        texts = [e["declaration"] for e in contract_functions]
        metadatas = contract_functions
        embeddings = model.encode(
            texts,
            convert_to_tensor=True,
            show_progress_bar=True,
            device=device,
            normalize_embeddings=True,
        )

        index = {
            "embeddings": embeddings,
            "metadatas": metadatas,
        }

        torch.save(index, embedding_output_path)
    else:
        index = torch.load(embedding_output_path)

    global_embedding_cache[embedding_output_path] = index
    return model, index


def search(
    function: dict,
    top_k: int,
    min_similarity: float = 0.0,
):
    repo = function["repo"].split("/")[-1]
    model, index = load_or_create_index(
        repo, function["file"], function["contract"], function["signature"]
    )

    query_embedding = model.encode(
        function["declaration"],
        convert_to_tensor=True,
        device=device,
        normalize_embeddings=True,
    )

    results = []

    scores = util.cos_sim(query_embedding, index["embeddings"])[0]
    filtered_indices = (scores > min_similarity).nonzero(as_tuple=True)[0]
    filtered_scores = scores[filtered_indices]

    top_k_scores = torch.topk(filtered_scores, k=min(top_k, len(filtered_scores)))

    for score, idx in zip(top_k_scores.values, filtered_indices[top_k_scores.indices]):
        results.append(
            {
                "score": score.item(),
                "metadata": index["metadatas"][idx],
            }
        )

    results = sorted(results, key=lambda r: r["score"], reverse=True)[:top_k]
    return results


def main():
    results = search(
        {
            "repo": "repo/createx",
    "file": "src/CreateX.sol",
    "contract": "CreateX",
    "contractType": "contract",
    "type": "function",
    "identifier": "deployCreate",
    "signature": "deployCreate(bytes)",
    "docs": "/**\n     * @dev Deploys a new contract via calling the `CREATE` opcode and using the creation\n     * bytecode `initCode` and `msg.value` as inputs. In order to save deployment costs,\n     * we do not sanity check the `initCode` length. Note that if `msg.value` is non-zero,\n     * `initCode` must have a `payable` constructor.\n     * @param initCode The creation bytecode.\n     * @return newContract The 20-byte address where the contract was deployed.\n     */",
    "returnType": "address",
    "body": " {\n        assembly (\"memory-safe\") {\n            newContract := create(callvalue(), add(initCode, 0x20), mload(initCode))\n        }\n        _requireSuccessfulContractCreation({newContract: newContract});\n        emit ContractCreation({newContract: newContract});\n    }\n",
    "definition": "/*                           CREATE                           */\n    \n\n    /**\n     * @dev Deploys a new contract via calling the `CREATE` opcode and using the creation\n     * bytecode `initCode` and `msg.value` as inputs. In order to save deployment costs,\n     * we do not sanity check the `initCode` length. Note that if `msg.value` is non-zero,\n     * `initCode` must have a `payable` constructor.\n     * @param initCode The creation bytecode.\n     * @return newContract The 20-byte address where the contract was deployed.\n     */\n    function deployCreate(bytes memory initCode) public payable returns (address newContract) {\n        assembly (\"memory-safe\") {\n            newContract := create(callvalue(), add(initCode, 0x20), mload(initCode))\n        }\n        _requireSuccessfulContractCreation({newContract: newContract});\n        emit ContractCreation({newContract: newContract});\n    }",
    "declaration": "/*                           CREATE                           */\n    \n\n    /**\n     * @dev Deploys a new contract via calling the `CREATE` opcode and using the creation\n     * bytecode `initCode` and `msg.value` as inputs. In order to save deployment costs,\n     * we do not sanity check the `initCode` length. Note that if `msg.value` is non-zero,\n     * `initCode` must have a `payable` constructor.\n     * @param initCode The creation bytecode.\n     * @return newContract The 20-byte address where the contract was deployed.\n     */\n    function deployCreate(bytes memory initCode) public payable returns (address newContract)",
    "visibility": "public",
        },
        3,
    )

    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
