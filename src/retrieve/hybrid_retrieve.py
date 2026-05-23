import json
from typing import Any

from retrieve.infile_retrieve import search as dense_search
from retrieve.infile_sparse_retrieve import search as sparse_search


def _result_key(metadata: dict[str, Any]) -> str:
    key_fields = (
        "file",
        "contract",
        "signature",
    )
    key_parts = [str(metadata.get(field, "")) for field in key_fields]
    return "|".join(key_parts)


def _reciprocal_rank_fusion_score(rank: int, rrf_k: int) -> float:
    return 1.0 / (rrf_k + rank + 1)


def _merge_ranked_results(
    ranked_results: list[list[dict[str, Any]]],
    rrf_k: int,
) -> list[dict[str, Any]]:
    fused_results: dict[str, dict[str, Any]] = {}

    for results in ranked_results:
        for rank, result in enumerate(results):
            metadata = result["metadata"]
            key = _result_key(metadata)

            if key not in fused_results:
                fused_results[key] = {
                    "score": 0.0,
                    "metadata": metadata,
                }

            fused_results[key]["score"] += _reciprocal_rank_fusion_score(rank, rrf_k)

    return sorted(fused_results.values(), key=lambda item: item["score"], reverse=True)


def search(
    function: dict,
    top_k: int,
    min_similarity: float = 0.0,
    min_score: float = 0.0,
    rrf_k: int = 60,
    dense_top_k: int | None = None,
    sparse_top_k: int | None = None,
):
    candidate_top_k = top_k * 5
    dense_results = dense_search(
        function,
        dense_top_k if dense_top_k is not None else candidate_top_k,
        min_similarity,
    )
    sparse_results = sparse_search(
        function,
        sparse_top_k if sparse_top_k is not None else candidate_top_k,
        min_score,
    )

    merged_results = _merge_ranked_results([dense_results, sparse_results], rrf_k)
    return merged_results[:top_k]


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
            "body": ' {\n        assembly ("memory-safe") {\n            newContract := create(callvalue(), add(initCode, 0x20), mload(initCode))\n        }\n        _requireSuccessfulContractCreation({newContract: newContract});\n        emit ContractCreation({newContract: newContract});\n    }\n',
            "definition": '/*                           CREATE                           */\n    \n\n    /**\n     * @dev Deploys a new contract via calling the `CREATE` opcode and using the creation\n     * bytecode `initCode` and `msg.value` as inputs. In order to save deployment costs,\n     * we do not sanity check the `initCode` length. Note that if `msg.value` is non-zero,\n     * `initCode` must have a `payable` constructor.\n     * @param initCode The creation bytecode.\n     * @return newContract The 20-byte address where the contract was deployed.\n     */\n    function deployCreate(bytes memory initCode) public payable returns (address newContract) {\n        assembly ("memory-safe") {\n            newContract := create(callvalue(), add(initCode, 0x20), mload(initCode))\n        }\n        _requireSuccessfulContractCreation({newContract: newContract});\n        emit ContractCreation({newContract: newContract});\n    }',
            "declaration": "/*                           CREATE                           */\n    \n\n    /**\n     * @dev Deploys a new contract via calling the `CREATE` opcode and using the creation\n     * bytecode `initCode` and `msg.value` as inputs. In order to save deployment costs,\n     * we do not sanity check the `initCode` length. Note that if `msg.value` is non-zero,\n     * `initCode` must have a `payable` constructor.\n     * @param initCode The creation bytecode.\n     * @return newContract The 20-byte address where the contract was deployed.\n     */\n    function deployCreate(bytes memory initCode) public payable returns (address newContract)",
            "visibility": "public",
        },
        3,
    )

    # results = [r["metadata"]["declaration"] for r in results]

    # print(len(results))
    # print(*results, sep="\n====================\n")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
