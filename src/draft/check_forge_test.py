import re
import subprocess

sample = {
    "repo": "repo/eigenlayer-contracts",
    "file": "src/contracts/multichain/ECDSACertificateVerifier.sol",
    "contract": "ECDSACertificateVerifier",
    "contractType": "contract",
    "type": "function",
    "identifier": "getOperatorInfo",
    "signature": "getOperatorInfo(OperatorSet,uint32,uint256)",
    "docs": "/// @inheritdoc IECDSACertificateVerifier",
    "return": "ECDSAOperatorInfo",
    "body": " {\n        bytes32 operatorSetKey = operatorSet.key();\n        require(operatorIndex < _numOperators[operatorSetKey][referenceTimestamp], IndexOutOfBounds());\n        return _operatorInfos[operatorSetKey][referenceTimestamp][operatorIndex];\n    }\n",
    "definition": "/// @inheritdoc IECDSACertificateVerifier\n    function getOperatorInfo(\n        OperatorSet memory operatorSet,\n        uint32 referenceTimestamp,\n        uint256 operatorIndex\n    ) external view returns (ECDSAOperatorInfo memory) {\n        bytes32 operatorSetKey = operatorSet.key();\n        require(operatorIndex < _numOperators[operatorSetKey][referenceTimestamp], IndexOutOfBounds());\n        return _operatorInfos[operatorSetKey][referenceTimestamp][operatorIndex];\n    }",
    "declaration": "/// @inheritdoc IECDSACertificateVerifier\n    function getOperatorInfo(\n        OperatorSet memory operatorSet,\n        uint32 referenceTimestamp,\n        uint256 operatorIndex\n    ) external view returns (ECDSAOperatorInfo memory)",
    "visibility": "external",
    "from": 322,
    "end": 333,
    "tests": ["test_getOperatorInfo()", "test_revert_indexOutOfBounds()"],
    "member": {
        "stateVariable": [
            {
                "file": "src/contracts/multichain/ECDSACertificateVerifierStorage.sol",
                "contract": "ECDSACertificateVerifierStorage",
                "identifier": "_numOperators",
                "definition": "/// @dev Mapping from referenceTimestamp to the number of operators\n    mapping(bytes32 operatorSetKey => mapping(uint32 referenceTimestamp => uint256 numOperators)) internal\n        _numOperators;",
            },
            {
                "file": "src/contracts/multichain/ECDSACertificateVerifierStorage.sol",
                "contract": "ECDSACertificateVerifierStorage",
                "identifier": "_operatorInfos",
                "definition": "/// @dev Mapping from operatorSetKey to referenceTimestamp to operatorInfos\n    mapping(bytes32 operatorSetKey => mapping(uint32 referenceTimestamp => mapping(uint256 => ECDSAOperatorInfo)))\n        internal _operatorInfos;",
            },
        ],
        "event": [],
        "error": [
            {
                "file": "src/contracts/interfaces/IECDSACertificateVerifier.sol",
                "contract": "IECDSACertificateVerifierErrors",
                "identifier": "IndexOutOfBounds",
                "signature": "IndexOutOfBounds()",
                "definition": "/// @notice Thrown when the operator index is out of bounds\n    /// @dev Error code: 0x40a42054\n    /// @dev We require a valid operator index to ensure the operator exists in the operator table\n    error IndexOutOfBounds();",
            }
        ],
        "function": [
            {
                "file": "src/contracts/libraries/OperatorSetLib.sol",
                "contract": "OperatorSetLib",
                "identifier": "key",
                "signature": "key(OperatorSet)",
                "definition": "function key(\n        OperatorSet memory os\n    ) internal pure returns (bytes32) {\n        return bytes32(abi.encodePacked(os.avs, uint96(os.id)));\n    }",
                "declaration": "function key(\n        OperatorSet memory os\n    ) internal pure returns (bytes32)",
                "visibility": "internal",
            }
        ],
        "struct": [
            {
                "file": "src/contracts/libraries/OperatorSetLib.sol",
                "contract": "",
                "identifier": "OperatorSet",
                "definition": "/// @notice An operator set identified by the AVS address and an identifier\n/// @param avs The address of the AVS this operator set belongs to\n/// @param id The unique identifier for the operator set\nstruct OperatorSet {\n    address avs;\n    uint32 id;\n}",
            },
            {
                "file": "src/contracts/interfaces/IOperatorTableCalculator.sol",
                "contract": "IOperatorTableCalculatorTypes",
                "identifier": "ECDSAOperatorInfo",
                "definition": "/// ECDSA Table Calculator Types\n\n    /// @notice A struct that contains information about a single operator for an ECDSA signing key\n    /// @param pubkey The address of the signing ECDSA key of the operator and not the operator address itself.\n    /// @param weights The weights of the operator for a single operatorSet\n    ///\n    /// @dev The `weights` array can be defined as a list of arbitrary stake types. For example,\n    ///      it can be [slashable_stake, delegated_stake, strategy_i_stake, ...]. Each stake type is an element in the array.\n    ///      The stake weights are defined by the operatorSet's `OperatorTableCalculator` and transported by the multichain protocol\n    ///\n    /// @dev An AVS defines the `weights` array based on the criteria it wants to use for distribution and verification of off-chain tasks.\n    ///      For example, a slashable operatorSet that wants to distribute some tasks based on `EIGEN` stake and other based on `stETH` stake would\n    ///      use [slashable_EIGEN_stake, slashable_stETH_stake] as the `weights` array\n    ///\n    /// @dev It is up to the AVS to define the `weights` array, which is used by the `IECDSACertificateVerifier` to verify Certificates\n    ///\n    /// @dev For each operator, the `weights` array should be the same length and composition, otherwise verification issues can arise\n    struct ECDSAOperatorInfo {\n        address pubkey;\n        uint256[] weights;\n    }",
            },
        ],
        "enum": [],
        "modifier": [],
        "contract": [],
        "interface": [],
        "library": [],
    },
}

match_tests = "|".join(
    [re.escape(test_signature) for test_signature in sample["tests"]]
)

test_process = subprocess.run(
    [
        "forge",
        "test",
        # "--color",
        # "never",
        # "--suppress-successful-traces",
        # "--skip",
        # "script",
        # "--threads",
        # "0",
        # "--fail-fast",
        "--dynamic-test-linking",
        "--match-test",
        f"{match_tests}",
    ],
    capture_output=True,
    cwd=sample["repo"],
    timeout=900,
)

captured_stdout = test_process.stdout.decode()

print(captured_stdout)
