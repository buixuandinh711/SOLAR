def format_members_with_location(members: list[dict]) -> list[str]:
    """Format member definitions with file and contract location information"""
    formatted = []
    for m in members:
        definition = m.get("definition", "")
        file_info = m.get("file", "")
        contract_info = m.get("contract", "")
        if file_info or contract_info:
            formatted.append(
                f"// File: {file_info}, Contract: {contract_info}\n{definition}\n"
            )
        else:
            formatted.append(definition)
    return formatted


def format_contract_with_entrypoint(contract: list[dict]) -> list[str]:
    formatted = []
    for m in contract:
        file_info = m.get("file", "")
        id = m.get("identifier", "")
        entrypoints = m.get("entrypoints", "")

        states = (
            f"\n\t{'\n\t'.join([s["typeName"] + " " + s["identifier"] for s in entrypoints["stateVariable"]])}"
            if entrypoints["stateVariable"]
            else ""
        )
        functions = (
            f"\n\t{'\n\t'.join([format_entry_point_function(s) for s in entrypoints["function"]])}"
            if entrypoints["function"]
            else ""
        )

        formatted.append(
            f"// File: {file_info}, Contract: {id}\ncontract {id} {{{states + functions}\n}}\n"
        )

    return formatted


def format_entry_point_function(func) -> str:
    returnType = func["returnType"]
    if returnType:
        returnText = " returns "
        isTuple = returnType.startswith("(") and returnType.endswith(")")
        returnText += returnType if isTuple else "(" + returnType + ")"
    else:
        returnText = ""
    return "function " + func["signature"] + returnText


def function_body_generator_prompt(
    repo: str, file: str, contract: str, function_declaration: str
) -> str:
    """Generate function body implementation from function declaration and contract context"""
    return f"""Generate a function body implementation for the following Solidity function declaration.

REQUIREMENT:
- Function body should not be wrapped in braces.
- Output should be in raw text format without formatting characters like backticks or newline escapes.
- You must using all available data to generate a function body even if there is no available context.

Repo: {repo}
File: {file}
Contract: {contract}
Function Declaration:
{function_declaration}
"""


def oracle_function_body_generator_prompt(
    repo: str,
    file: str,
    contract: str,
    function_declaration: str,
    used_states: list[dict],
    used_functions: list[dict],
    used_modifiers: list[dict],
    used_events: list[dict],
    used_structs: list[dict],
    used_enums: list[dict],
    used_errors: list[dict],
    used_contracts: list[dict],
    used_interfaces: list[dict],
    used_libraries: list[dict],
) -> str:
    """Generate a function body using only the exact in-contract elements it references (oracle mode)"""

    states_formatted = format_members_with_location(used_states)
    functions_formatted = format_members_with_location(used_functions)
    modifiers_formatted = format_members_with_location(used_modifiers)
    events_formatted = format_members_with_location(used_events)
    structs_formatted = format_members_with_location(used_structs)
    enums_formatted = format_members_with_location(used_enums)
    errors_formatted = format_members_with_location(used_errors)
    contracts_formatted = format_contract_with_entrypoint(used_contracts)
    interfaces_formatted = format_contract_with_entrypoint(used_interfaces)
    libraries_formatted = [
        f"// File: {l.get('file', '')}\n{l.get('contract', '')}\n"
        for l in used_libraries
    ]

    exact_elements = f"""State Variables:
{chr(10).join(states_formatted) if states_formatted else 'None'}

Functions:
{chr(10).join(functions_formatted) if functions_formatted else 'None'}

Modifiers:
{chr(10).join(modifiers_formatted) if modifiers_formatted else 'None'}

Events:
{chr(10).join(events_formatted) if events_formatted else 'None'}

Structs:
{chr(10).join(structs_formatted) if structs_formatted else 'None'}

Enums:
{chr(10).join(enums_formatted) if enums_formatted else 'None'}

Errors:
{chr(10).join(errors_formatted) if errors_formatted else 'None'}

Contracts:
{chr(10).join(contracts_formatted) if contracts_formatted else 'None'}

Interfaces:
{chr(10).join(interfaces_formatted) if interfaces_formatted else 'None'}

Libraries:
{chr(10).join(libraries_formatted) if libraries_formatted else 'None'}"""

    return f"""Generate a function body implementation for the following Solidity function declaration.

REQUIREMENT:
- Function body should not be wrapped in braces.
- Output should be in raw text format without formatting characters like backticks or newline escapes.
- Do not use undeclared identifiers, strictly use ONLY the provided exact in-contract elements (oracle mode).

Repo: {repo}
File: {file}
Contract: {contract}
Function Declaration:
{function_declaration}

Exact and The ONLY elements should be used in this function:
{exact_elements}
"""


def in_file_function_body_generator_prompt(
    repo: str, file: str, contract: str, function_declaration: str, in_file_context: str
) -> str:
    """Generate function body implementation from function declaration and in-file context"""
    return f"""Generate a function body implementation for the following Solidity function declaration.

REQUIREMENT:
- Function body should not be wrapped in braces.
- Output should be in raw text format without formatting characters like backticks or newline escapes.
- Leverage components from provided context.

Repo: {repo}
File: {file}
Contract: {contract}
Function Declaration:
{function_declaration}

In-File Context:
{in_file_context}
"""


def similar_function_body_generator_prompt(
    repo: str,
    file: str,
    contract: str,
    function_declaration: str,
    similar_functions: list[dict],
) -> str:
    """Generate a function body using similar in-file functions and their used elements"""

    return f"""Generate a function body implementation for the following Solidity function declaration.

REQUIREMENT:
- Function body should not be wrapped in braces.
- Output should be in raw text format without formatting characters like backticks or newline escapes.
- Refer to provided similar functions defined in the contract.

Repo: {repo}
File: {file}
Contract: {contract}
Function Declaration:
{function_declaration}

Similar functions:
{chr(10).join(format_members_with_location(similar_functions)) if similar_functions else 'None'}
"""


def oracle_similar_function_body_generator_prompt(
    repo: str,
    file: str,
    contract: str,
    function_declaration: str,
    used_states: list[dict],
    used_functions: list[dict],
    used_modifiers: list[dict],
    used_events: list[dict],
    used_structs: list[dict],
    used_enums: list[dict],
    used_errors: list[dict],
    used_contracts: list[dict],
    used_interfaces: list[dict],
    used_libraries: list[dict],
    similar_functions: list[dict],
) -> str:
    """Generate a function body using oracle exact elements and similar in-file functions"""

    states_formatted = format_members_with_location(used_states)
    functions_formatted = format_members_with_location(used_functions)
    modifiers_formatted = format_members_with_location(used_modifiers)
    events_formatted = format_members_with_location(used_events)
    structs_formatted = format_members_with_location(used_structs)
    enums_formatted = format_members_with_location(used_enums)
    errors_formatted = format_members_with_location(used_errors)
    contracts_formatted = format_contract_with_entrypoint(used_contracts)
    interfaces_formatted = format_contract_with_entrypoint(used_interfaces)
    libraries_formatted = [
        f"// File: {l.get('file', '')}\n{l.get('contract', '')}\n"
        for l in used_libraries
    ]

    exact_elements = f"""State Variables:
{chr(10).join(states_formatted) if states_formatted else 'None'}

Functions:
{chr(10).join(functions_formatted) if functions_formatted else 'None'}

Modifiers:
{chr(10).join(modifiers_formatted) if modifiers_formatted else 'None'}

Events:
{chr(10).join(events_formatted) if events_formatted else 'None'}

Structs:
{chr(10).join(structs_formatted) if structs_formatted else 'None'}

Enums:
{chr(10).join(enums_formatted) if enums_formatted else 'None'}

Errors:
{chr(10).join(errors_formatted) if errors_formatted else 'None'}

Contracts:
{chr(10).join(contracts_formatted) if contracts_formatted else 'None'}

Interfaces:
{chr(10).join(interfaces_formatted) if interfaces_formatted else 'None'}

Libraries:
{chr(10).join(libraries_formatted) if libraries_formatted else 'None'}"""

    return f"""Generate a function body implementation for the following Solidity function declaration.

REQUIREMENT:
- Function body should not be wrapped in braces.
- Output should be in raw text format without formatting characters like backticks or newline escapes.
- Prefer using ONLY the provided exact in-contract elements (oracle mode) when possible.
- Refer to provided similar in-file functions to guide control flow and implementation style.

Repo: {repo}
File: {file}
Contract: {contract}
Function Declaration:
{function_declaration}

Exact in-contract elements:
{exact_elements}

Similar functions in the contract:
{chr(10).join(format_members_with_location(similar_functions)) if similar_functions else 'None'}
"""


def list_state_body_generator_prompt(
    repo: str,
    file: str,
    contract: str,
    function_declaration: str,
    similar_functions: list[dict],
    used_states: list[dict],
    used_events: list[dict],
    used_errors: list[dict],
    used_structs: list[dict],
    used_enums: list[dict],
    used_contracts: list[dict],
    used_interfaces: list[dict],
) -> str:
    """Generate a function body using similar in-file functions and list of states, events, errors and types in the contract"""

    states_formatted = format_members_with_location(used_states)
    events_formatted = format_members_with_location(used_events)
    errors_formatted = format_members_with_location(used_errors)
    structs_formatted = format_members_with_location(used_structs)
    enums_formatted = format_members_with_location(used_enums)
    contracts_formatted = format_contract_with_entrypoint(used_contracts)
    interfaces_formatted = format_contract_with_entrypoint(used_interfaces)

    exact_elements = f"""State Variables:
{chr(10).join(states_formatted) if states_formatted else 'None'}

Events:
{chr(10).join(events_formatted) if events_formatted else 'None'}

Errors:
{chr(10).join(errors_formatted) if errors_formatted else 'None'}

Structs:
{chr(10).join(structs_formatted) if structs_formatted else 'None'}

Enums:
{chr(10).join(enums_formatted) if enums_formatted else 'None'}

Contracts:
{chr(10).join(contracts_formatted) if contracts_formatted else 'None'}

Interfaces:
{chr(10).join(interfaces_formatted) if interfaces_formatted else 'None'}"""

    return f"""Generate a function body implementation for the following Solidity function declaration.

REQUIREMENT:
- Function body should not be wrapped in braces.
- Output should be in raw text format without formatting characters like backticks or newline escapes.
- Refer to provided similar in-file functions.
- Choose and use suitable state variables, events, errors in the contract provided.

Repo: {repo}
File: {file}
Contract: {contract}
Function Declaration:
{function_declaration}

Similar functions in the contract:
{chr(10).join(format_members_with_location(similar_functions)) if similar_functions else 'None'}

State variables, events, errors and types used in the contract:
{exact_elements}
"""

def list_state_only_body_generator_prompt(
    repo: str,
    file: str,
    contract: str,
    function_declaration: str,
    used_states: list[dict],
    used_events: list[dict],
    used_errors: list[dict],
    used_structs: list[dict],
    used_enums: list[dict],
    used_contracts: list[dict],
    used_interfaces: list[dict],
) -> str:
    """Generate a function body using similar in-file functions and list of states, events, errors and types in the contract"""

    states_formatted = format_members_with_location(used_states)
    events_formatted = format_members_with_location(used_events)
    errors_formatted = format_members_with_location(used_errors)
    structs_formatted = format_members_with_location(used_structs)
    enums_formatted = format_members_with_location(used_enums)
    contracts_formatted = format_contract_with_entrypoint(used_contracts)
    interfaces_formatted = format_contract_with_entrypoint(used_interfaces)

    exact_elements = f"""State Variables:
{chr(10).join(states_formatted) if states_formatted else 'None'}

Events:
{chr(10).join(events_formatted) if events_formatted else 'None'}

Errors:
{chr(10).join(errors_formatted) if errors_formatted else 'None'}

Structs:
{chr(10).join(structs_formatted) if structs_formatted else 'None'}

Enums:
{chr(10).join(enums_formatted) if enums_formatted else 'None'}

Contracts:
{chr(10).join(contracts_formatted) if contracts_formatted else 'None'}

Interfaces:
{chr(10).join(interfaces_formatted) if interfaces_formatted else 'None'}"""

    return f"""Generate a function body implementation for the following Solidity function declaration.

REQUIREMENT:
- Function body should not be wrapped in braces.
- Output should be in raw text format without formatting characters like backticks or newline escapes.
- Choose and use suitable state variables, events, errors in the contract provided.

Repo: {repo}
File: {file}
Contract: {contract}
Function Declaration:
{function_declaration}

State variables, events, errors and types used in the contract:
{exact_elements}
"""
