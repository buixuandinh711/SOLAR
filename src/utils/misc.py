def get_related_types(retrieval_results, entry, element_type):
    from_state_vars = [
        ele
        for state in retrieval_results["stateVariable"]
        if "member" in state and element_type in state["member"]
        for ele in state["member"][element_type]
    ]
    from_signature = (
        entry["signatureElements"][element_type]
        if "signatureElements" in entry and element_type in entry["signatureElements"]
        else []
    )
    element_dict = {ele["location"]: ele for ele in from_state_vars + from_signature}
    return list(element_dict.values())


def get_oracle_retrieval_results(entry: dict) -> dict:
    """Build retrieval payload from oracle member annotations for one entry."""

    member_dict = entry.get("member", {})
    retrieval_results = {}

    for member_type in [
        "stateVariable",
        "function",
        "modifier",
        "event",
        "struct",
        "enum",
        "error",
        "contract",
        "interface",
        "library",
    ]:
        retrieval_results[member_type] = member_dict.get(member_type, [])

    for element_type in [
        "struct",
        "enum",
        "contract",
        "interface",
    ]:
        from_state_vars = [
            ele
            for state in retrieval_results["stateVariable"]
            if "member" in state and element_type in state["member"]
            for ele in state["member"][element_type]
        ]

        from_used_func = [
            ele
            for func in retrieval_results["function"]
            if "signatureElements" in func and element_type in func["signatureElements"]
            for ele in func["signatureElements"][element_type]
        ]

        element_dict = {
            ele["location"]: ele
            for ele in from_state_vars + from_used_func + retrieval_results[element_type]
        }
        retrieval_results[element_type] = list(element_dict.values())

    return retrieval_results
