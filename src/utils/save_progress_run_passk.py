import json
import os
import hashlib
from datetime import datetime
from typing import Any, Dict, List


PROGRESS_FOLDER = "temp/progress_run_passk"
os.makedirs(PROGRESS_FOLDER, exist_ok=True)


def normalize_model_name(model: str) -> str:
    return model.replace("/", "-").replace(":", "-")


def get_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _build_run_id(
    method: str,
    model: str,
    total_samples: int,
    input_hash: str,
) -> str:
    model_normalized = normalize_model_name(model)
    return f"{method}__{model_normalized}__samples{total_samples}__{input_hash[:12]}"


def get_progress_file_path(
    method: str,
    model: str,
    total_samples: int,
    input_hash: str,
) -> str:
    run_id = _build_run_id(method, model, total_samples, input_hash)
    return os.path.join(PROGRESS_FOLDER, f"progress_{run_id}.json")


def _compute_progress_counts(state: Dict[str, Any], total_samples_limit: int) -> Dict[str, int]:
    completed_samples = 0
    completed_predictions = 0
    total_predictions = 0

    for sample_state in state["samples"]:
        expected = min(sample_state["total_predictions"], total_samples_limit)
        done = min(len(sample_state["results"]), expected)
        completed_predictions += done
        total_predictions += expected
        if done >= expected:
            completed_samples += 1

    return {
        "completed_samples": completed_samples,
        "total_samples": len(state["samples"]),
        "completed_predictions": completed_predictions,
        "total_predictions": total_predictions,
    }


def save_state(state: Dict[str, Any], progress_file: str, total_samples: int) -> None:
    progress_counts = _compute_progress_counts(state, total_samples)
    state["progress"] = progress_counts
    if progress_counts["total_predictions"] > 0:
        pct = progress_counts["completed_predictions"] / progress_counts["total_predictions"]
        state["progress"]["percentage"] = round(pct * 100, 2)
    else:
        state["progress"]["percentage"] = 0.0

    state["updated_at"] = datetime.utcnow().isoformat() + "Z"

    with open(progress_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def load_or_init_state(
    method: str,
    model: str,
    total_samples: int,
    input_file: str,
    input_hash: str,
    generation_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    progress_file = get_progress_file_path(method, model, total_samples, input_hash)

    if os.path.exists(progress_file):
        try:
            with open(progress_file, "r", encoding="utf-8") as f:
                state = json.load(f)

            meta = state.get("meta", {})
            if (
                meta.get("method") == method
                and meta.get("model") == model
                and meta.get("total_samples") == total_samples
                and meta.get("input_file") == input_file
                and meta.get("input_hash") == input_hash
                and len(state.get("samples", [])) == len(generation_results)
            ):
                return state
        except Exception:
            pass

    now = datetime.utcnow().isoformat() + "Z"
    state = {
        "meta": {
            "method": method,
            "model": model,
            "total_samples": total_samples,
            "input_file": input_file,
            "input_hash": input_hash,
        },
        "created_at": now,
        "updated_at": now,
        "samples": [
            {
                "total_predictions": len(sample.get("predicted_bodies", [])[:total_samples]),
                "results": [],
            }
            for sample in generation_results
        ],
        "progress": {
            "completed_samples": 0,
            "total_samples": len(generation_results),
            "completed_predictions": 0,
            "total_predictions": sum(
                len(sample.get("predicted_bodies", [])[:total_samples])
                for sample in generation_results
            ),
            "percentage": 0.0,
        },
    }
    save_state(state, progress_file, total_samples)
    return state
