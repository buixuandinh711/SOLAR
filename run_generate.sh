METHODS=("zero-shot" "in-file" "oracle" "list-state")
CONFIG_FILE="config/api_keys_openrouter.json"
MODELS=("openai/gpt-oss-120b" "deepseek/deepseek-v3.2" "qwen/qwen3-coder-next")
NUM_GENERATIONS=5

for method in "${METHODS[@]}"; do
    for model in "${MODELS[@]}"; do
        python src/generate.py --method "$method" --config "$CONFIG_FILE" --model "$model" --num-generations "$NUM_GENERATIONS"
    done
done

for method in "${METHODS[@]}"; do
    python src/generate.py --method "$method" --config "config/api_keys.json" --model "gemini-3-flash-preview" --num-generations "$NUM_GENERATIONS"
done
 