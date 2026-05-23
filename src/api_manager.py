import json
import time
from typing import List, Dict
import re
from pathlib import Path
from threading import Lock
from openai import OpenAI, RateLimitError


class LlmApiManager:

    def __init__(
        self,
        config_path: str,
        model: str,
    ):
        self.config_path = config_path
        self.config = self._load_config()
        self.supported_models = self.config.get("supported_models") or []
        if not self.supported_models:
            raise ValueError(
                "supported_models list is required in the API config file."
            )
        if model not in self.supported_models:
            raise ValueError(
                f"Model '{model}' is not supported. Supported models: {self.supported_models}"
            )

        self.model = model
        self.current_key_index = 0
        self._key_lock = Lock()

    def _load_config(self) -> Dict:
        """Load API configuration from JSON file"""
        config_file = Path(self.config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"API config file not found: {self.config_path}")

        with open(config_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _get_enabled_keys(self) -> List[Dict]:
        """Get list of enabled OpenAI API keys"""
        return [
            key for key in self.config.get("api_keys", []) if key.get("enabled", True)
        ]

    def _get_current_key(self):
        """Get the current API key and rotate to the next one for next request"""
        with self._key_lock:
            enabled_keys = self._get_enabled_keys()
            if not enabled_keys:
                raise RuntimeError("No enabled API keys available")

            current_key = enabled_keys[self.current_key_index]
            print(
                f"Using API key: {current_key['name']} (Key {self.current_key_index + 1}/{len(enabled_keys)})"
            )

            self.current_key_index = (self.current_key_index + 1) % len(enabled_keys)

        return current_key

    def make_request(self, prompt: str, system_prompt: str = None) -> str:
        """Make a request with proactive key rotation and fallback on failure"""
        max_retries = len(self._get_enabled_keys())
        retry_delay = self.config.get("retry_delay", 30)

        for attempt in range(max_retries):
            try:
                current_key = self._get_current_key()
                client = OpenAI(
                    api_key=current_key["key"], base_url=self.config.get("base_url")
                )

                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})

                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.8,
                    max_tokens=30000,
                    # reasoning_effort="medium",
                )

                result = response.choices[0].message.content

                if result is None:
                    print(response)
                    raise ValueError("API returned empty response content")

                return result

            except RateLimitError as e:
                print(f"Rate limit exceeded with {current_key['name']}: {str(e)}")

                if attempt == max_retries - 1:
                    raise e

                print(f"Retrying with next API key after {retry_delay} seconds...")
                time.sleep(retry_delay)

            except Exception as e:
                print(f"Request failed with {current_key['name']}: {str(e)}")

                if attempt == max_retries - 1:
                    raise e

                print(f"Retrying with next API key after {retry_delay} seconds...")
                time.sleep(retry_delay)

        raise RuntimeError("All API keys failed")

    def generate_function_body(self, prompt: str) -> str:
        """Generate response using a prompt string with automatic retry and key rotation"""
        result = self.make_request(prompt)
        result = self._clean_response(result)
        return result

    def _clean_response(self, response: str) -> str:
        """Clean the response by removing markdown code blocks if present"""
        if response.startswith("```"):
            response = re.sub(r"^```(?:solidity|sol|sol3)?\n?", "", response)
            response = re.sub(r"\n?```$", "", response)
        return response.strip()
