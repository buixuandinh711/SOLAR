import json

with open("config/gemini_api_keys.txt", "r") as f:
    source = f.readlines()

    config = {"gemini_api_keys": [], "retry_delay": 10}

for i, key in enumerate(source):
    config["gemini_api_keys"].append(
        {
            "key": key.strip(),
            "name": f"Test {i + 1}",
            "enabled": True,
        }
    )

    with open("config/api_keys.json", "w") as outfile:
        json.dump(config, outfile, indent=4)
