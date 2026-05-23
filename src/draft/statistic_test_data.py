import json

with open(
    "out/unified_data/test_data_unified.json",
    "r",
    encoding="utf-8",
) as f:
    test_data = json.load(f)

declarations = []

for entry in test_data:
    declaration = entry.get("declaration")
    declarations.append(declaration)

declarations.sort(key=len)
for declaration in declarations:
    print(declaration + " " + str(len(declaration)))

print("=" * 100)

definitions = []
for entry in test_data:
    definition = entry.get("definition")
    definitions.append(definition)

definitions.sort(key=len)
for definition in definitions:
    print(definition + " " + str(len(definition)))
