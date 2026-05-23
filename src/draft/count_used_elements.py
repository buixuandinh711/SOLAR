import json
from collections import Counter


TEST_DATA_FILE = "out/unified_data/evaluation/generation_results_list-state_openai-gpt-5.1-codex-mini.json"


with open(TEST_DATA_FILE, "r", encoding="utf-8") as file_handle:
    test_data = json.load(file_handle)


def count_direct_elements(section):
    if not isinstance(section, dict):
        return 0

    return sum(len(value) for value in section.values() if isinstance(value, list))


def count_used_elements(sample):
    member_count = count_direct_elements(sample.get("member", {}))
    signature_count = count_direct_elements(sample.get("signatureElements", {}))
    return member_count + signature_count


def count_member_elements(sample):
    return count_direct_elements(sample.get("member", {}))


def count_signature_elements(sample):
    return count_direct_elements(sample.get("signatureElements", {}))


member_counter = Counter()
signature_counter = Counter()
total_counter = Counter()

for sample in test_data:
    member_count = count_member_elements(sample)
    signature_count = count_signature_elements(sample)
    used_count = member_count + signature_count

    member_counter[member_count] += 1
    signature_counter[signature_count] += 1
    total_counter[used_count] += 1

    if used_count > 20:
        print(sample["signature"])




def print_counter(title, counter):
    print(title)
    for element_count in sorted(counter):
        print(f"{element_count}: {counter[element_count]}")


print_counter("Member element count per sample:", member_counter)
print()
print_counter("Signature element count per sample:", signature_counter)
print()
print_counter("Total used elements per sample:", total_counter)