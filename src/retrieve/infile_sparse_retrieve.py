import json
import os
import re
import pickle
from rank_bm25 import BM25Okapi


os.makedirs("out/unified_data/sparse_index/", exist_ok=True)

# Cache for indexes to avoid reloading from disk repeatedly
global_index_cache = {}


# Local tokenizer that mirrors `preprocess_text` in `sparse_retrieve.py`.
# We intentionally do NOT import from that file; this is a self-contained copy.
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string

# Ensure required NLTK data is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))


def _preprocess_text(text: str):
    text = text.lower()

    # Remove Solidity-style comments
    text = re.sub(r"///.*?\n", " ", text)
    text = re.sub(r"//.*?\n", " ", text)
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)

    # Remove non-word characters
    text = re.sub(r"[^\w\s]", " ", text)

    tokens = word_tokenize(text)

    tokens = [
        token
        for token in tokens
        if token not in stop_words
        and token not in string.punctuation
        and len(token) > 2
    ]

    tokens = [stemmer.stem(token) for token in tokens]

    return tokens


def _preprocess_identifier(text: str):
    # Split camelCase (e.g. transferFrom -> transfer From) and
    # convert separators like underscores to spaces for identifiers.
    if not isinstance(text, str):
        text = str(text)

    # Replace underscores with spaces
    text = text.replace("_", " ")

    # Insert space between a lower-case/digit and upper-case letter
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)

    # Lowercase and remove non-word characters
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)

    tokens = word_tokenize(text)

    tokens = [
        token
        for token in tokens
        if token not in stop_words
        and token not in string.punctuation
        and len(token) > 2
    ]

    tokens = [stemmer.stem(token) for token in tokens]

    return tokens


def _preprocess(func_obj):
    decl = func_obj.get("declaration", "") or ""
    ident = func_obj.get("identifier", "") or ""
    decl_tokens = _preprocess_text(decl)
    ident_tokens = _preprocess_identifier(ident)
    merged = decl_tokens + ident_tokens

    return merged


def load_or_create_index(repo: str, file: str, contract: str, signature: str):
    global global_index_cache

    embedding_input_path = f"dataset/{repo}.json"
    index_output_path = f"out/unified_data/sparse_index/index_{repo}_{file.replace('/', '-')}_{contract}_{signature}.pt"

    if index_output_path in global_index_cache:
        return global_index_cache[index_output_path]

    if not os.path.exists(index_output_path):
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
                for c in entry_contract.get("inheritance", [])
                if entry_contract["identifier"] in c.get("name", "")
            ]
        else:
            parent_contracts = []

        contract_elements = [
            e
            for e in dataset
            if (
                e.get("file") == file
                and e.get("contract") == contract
                and not (
                    e.get("type") == "function" and e.get("signature") == signature
                )
            )
            or any(
                contract_entry.get("file") == e.get("file")
                and contract_entry.get("name") == e.get("contract")
                for contract_entry in parent_contracts
            )
        ]

        contract_functions = [
            e for e in contract_elements if e.get("type") == "function"
        ]

        # Tokenize declaration and identifier independently, then merge
        # their token lists. This ensures identifier parts (camelCase,
        # underscores) are treated separately but kept associated with
        # the same function entry.
        metadatas = contract_functions
        tokenized_texts = []
        for e in contract_functions:
            preprocessed_entry = _preprocess(e)
            tokenized_texts.append(preprocessed_entry)

        bm25 = BM25Okapi(tokenized_texts)

        index = {
            "bm25": bm25,
            "tokens": tokenized_texts,
            "metadatas": metadatas,
        }

        try:
            with open(index_output_path, "wb") as _f:
                pickle.dump(index, _f)
        except Exception:
            pass
    else:
        with open(index_output_path, "rb") as _f:
            index = pickle.load(_f)

        if not isinstance(index, dict) or "bm25" not in index:
            raise ValueError(
                f"Index file {index_output_path} is not a valid sparse index. Remove it to allow rebuild."
            )

    global_index_cache[index_output_path] = index
    return index


def search(function: dict, top_k: int, min_score: float = 0.0):
    repo = function["repo"].split("/")[-1]
    index = load_or_create_index(
        repo,
        function.get("file", ""),
        function.get("contract", ""),
        function.get("signature", ""),
    )

    bm25 = index["bm25"]
    # Tokenize declaration and identifier independently for the query,
    # then merge tokens so both parts influence BM25 scoring.
    query_tokens = _preprocess(function)
    scores = bm25.get_scores(query_tokens)

    results = []

    # collect indices with score > min_score
    scored_indices = [(i, float(s)) for i, s in enumerate(scores) if s > min_score]
    scored_indices.sort(key=lambda x: x[1], reverse=True)

    for i, s in scored_indices[:top_k]:
        results.append({"score": s, "metadata": index["metadatas"][i]})

    return results


def main():
    results = search(
        {
            "repo": "repo/createx",
            "file": "src/CreateX.sol",
            "contract": "CreateX",
            "contractType": "contract",
            "type": "function",
            "identifier": "deployCreate3",
            "signature": "deployCreate3(bytes32,bytes)",
            "docs": "/**\n     * @dev Deploys a new contract via employing the `CREATE3` pattern (i.e. without an initcode\n     * factor) and using the salt value `salt`, the creation bytecode `initCode`, and `msg.value`\n     * as inputs. In order to save deployment costs, we do not sanity check the `initCode` length.\n     * Note that if `msg.value` is non-zero, `initCode` must have a `payable` constructor. This\n     * implementation is based on Solmate:\n     * https://web.archive.org/web/20230921113832/https://raw.githubusercontent.com/transmissions11/solmate/e8f96f25d48fe702117ce76c79228ca4f20206cb/src/utils/CREATE3.sol.\n     * @param salt The 32-byte random value used to create the proxy contract address.\n     * @param initCode The creation bytecode.\n     * @return newContract The 20-byte address where the contract was deployed.\n     * @custom:security We strongly recommend implementing a permissioned deploy protection by setting\n     * the first 20 bytes equal to `msg.sender` in the `salt` to prevent maliciously intended frontrun\n     * proxy deployments on other chains.\n     */",
            "returnType": "address",
            "body": ' {\n        bytes32 guardedSalt = _guard({salt: salt});\n        bytes memory proxyChildBytecode = hex"67_36_3d_3d_37_36_3d_34_f0_3d_52_60_08_60_18_f3";\n        address proxy;\n        assembly ("memory-safe") {\n            proxy := create2(0, add(proxyChildBytecode, 32), mload(proxyChildBytecode), guardedSalt)\n        }\n        if (proxy == address(0)) {\n            revert FailedContractCreation({emitter: _SELF});\n        }\n        emit Create3ProxyContractCreation({newContract: proxy, salt: guardedSalt});\n\n        newContract = computeCreate3Address({salt: guardedSalt});\n        (bool success, ) = proxy.call{value: msg.value}(initCode);\n        _requireSuccessfulContractCreation({success: success, newContract: newContract});\n        emit ContractCreation({newContract: newContract});\n    }\n',
            "definition": '/*                           CREATE3                          */\n    \n\n    /**\n     * @dev Deploys a new contract via employing the `CREATE3` pattern (i.e. without an initcode\n     * factor) and using the salt value `salt`, the creation bytecode `initCode`, and `msg.value`\n     * as inputs. In order to save deployment costs, we do not sanity check the `initCode` length.\n     * Note that if `msg.value` is non-zero, `initCode` must have a `payable` constructor. This\n     * implementation is based on Solmate:\n     * https://web.archive.org/web/20230921113832/https://raw.githubusercontent.com/transmissions11/solmate/e8f96f25d48fe702117ce76c79228ca4f20206cb/src/utils/CREATE3.sol.\n     * @param salt The 32-byte random value used to create the proxy contract address.\n     * @param initCode The creation bytecode.\n     * @return newContract The 20-byte address where the contract was deployed.\n     * @custom:security We strongly recommend implementing a permissioned deploy protection by setting\n     * the first 20 bytes equal to `msg.sender` in the `salt` to prevent maliciously intended frontrun\n     * proxy deployments on other chains.\n     */\n    function deployCreate3(bytes32 salt, bytes memory initCode) public payable returns (address newContract) {\n        bytes32 guardedSalt = _guard({salt: salt});\n        bytes memory proxyChildBytecode = hex"67_36_3d_3d_37_36_3d_34_f0_3d_52_60_08_60_18_f3";\n        address proxy;\n        assembly ("memory-safe") {\n            proxy := create2(0, add(proxyChildBytecode, 32), mload(proxyChildBytecode), guardedSalt)\n        }\n        if (proxy == address(0)) {\n            revert FailedContractCreation({emitter: _SELF});\n        }\n        emit Create3ProxyContractCreation({newContract: proxy, salt: guardedSalt});\n\n        newContract = computeCreate3Address({salt: guardedSalt});\n        (bool success, ) = proxy.call{value: msg.value}(initCode);\n        _requireSuccessfulContractCreation({success: success, newContract: newContract});\n        emit ContractCreation({newContract: newContract});\n    }',
            "declaration": "/*                           CREATE3                          */\n    \n\n    /**\n     * @dev Deploys a new contract via employing the `CREATE3` pattern (i.e. without an initcode\n     * factor) and using the salt value `salt`, the creation bytecode `initCode`, and `msg.value`\n     * as inputs. In order to save deployment costs, we do not sanity check the `initCode` length.\n     * Note that if `msg.value` is non-zero, `initCode` must have a `payable` constructor. This\n     * implementation is based on Solmate:\n     * https://web.archive.org/web/20230921113832/https://raw.githubusercontent.com/transmissions11/solmate/e8f96f25d48fe702117ce76c79228ca4f20206cb/src/utils/CREATE3.sol.\n     * @param salt The 32-byte random value used to create the proxy contract address.\n     * @param initCode The creation bytecode.\n     * @return newContract The 20-byte address where the contract was deployed.\n     * @custom:security We strongly recommend implementing a permissioned deploy protection by setting\n     * the first 20 bytes equal to `msg.sender` in the `salt` to prevent maliciously intended frontrun\n     * proxy deployments on other chains.\n     */\n    function deployCreate3(bytes32 salt, bytes memory initCode) public payable returns (address newContract)",
            "visibility": "public",
            "from": 610,
            "end": 646,
            "location": "src/CreateX.sol:34355",
        },
        3,
    )

    # results = [r["metadata"]["declaration"] for r in results]

    # print(len(results))
    # print(*results, sep="\n====================\n")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
