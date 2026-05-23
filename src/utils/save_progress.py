import json
import os
import hashlib


PROGRESS_FOLDER = "temp/progress"
os.makedirs(PROGRESS_FOLDER, exist_ok=True)


def normalize_model_name(model):
    """Normalize model name for safe use in file paths"""
    return model.replace("/", "-").replace(":", "-")


def save_progress(completed, total, method, model, test_file, test_hash):
    """Simple progress saving function with resume capability"""
    os.makedirs(PROGRESS_FOLDER, exist_ok=True)

    model_normalized = normalize_model_name(model)
    file_id = test_hash[:8]
    progress_file = os.path.join(
        PROGRESS_FOLDER,
        f"progress_{method}_{model_normalized}_{file_id}.json",
    )
    progress_data = {
        "test_data_file": test_file,
        "test_data_hash": test_hash,
        "completed": completed,
        "total": total,
        "percentage": round(completed / total * 100, 1),
    }
    with open(progress_file, "w") as f:
        json.dump(progress_data, f, indent=2)


def load_progress(method, model, test_file, test_hash):
    """Load progress if exists and matches current test data"""
    model_normalized = normalize_model_name(model)
    file_id = test_hash[:8]
    progress_file = os.path.join(
        PROGRESS_FOLDER,
        f"progress_{method}_{model_normalized}_{file_id}.json",
    )
    if not os.path.exists(progress_file):
        return 0

    try:
        with open(progress_file, "r") as f:
            progress_data = json.load(f)

        if (
            progress_data.get("test_data_file") == test_file
            and progress_data.get("test_data_hash") == test_hash
        ):
            return progress_data.get("completed", 0)
    except:
        pass

    return 0


def get_file_hash(filepath):
    """Get hash of file content"""
    with open(filepath, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def save_result(result, method, model, test_file, test_hash):
    """Simple result saving function"""
    model_normalized = normalize_model_name(model)
    file_id = test_hash[:8]
    results_file = os.path.join(
        PROGRESS_FOLDER,
        f"results_{method}_{model_normalized}_{file_id}.txt",
    )
    with open(results_file, "a") as f:
        f.write(json.dumps(result) + "\n")


def load_existing_results(method, model, test_file, test_hash):
    """Load existing results from temp file if resuming"""
    model_normalized = normalize_model_name(model)
    file_id = test_hash[:8]
    results_file = os.path.join(
        PROGRESS_FOLDER,
        f"results_{method}_{model_normalized}_{file_id}.txt",
    )
    results = []
    if os.path.exists(results_file):
        with open(results_file, "r") as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
    return results


def clear_progress(method, model, test_hash):
    """Delete saved progress and temp results for a specific run key."""
    model_normalized = normalize_model_name(model)
    file_id = test_hash[:8]

    progress_file = os.path.join(
        PROGRESS_FOLDER,
        f"progress_{method}_{model_normalized}_{file_id}.json",
    )
    results_file = os.path.join(
        PROGRESS_FOLDER,
        f"results_{method}_{model_normalized}_{file_id}.txt",
    )

    for path in [progress_file, results_file]:
        if os.path.exists(path):
            os.remove(path)
