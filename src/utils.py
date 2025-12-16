"""
Utility Functions for DE-SAN.
"""

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Any, Tuple


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    import torch
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(data: Any, path: str) -> None:
    """Save data to JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> Any:
    """Load data from JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(data: List[Dict], path: str) -> None:
    """Save data to JSONL file."""
    with open(path, "w", encoding="utf-8") as f:
        for row in data:
            f.write(json.dumps(row) + "\n")


def load_jsonl(path: str) -> List[Dict]:
    """Load data from JSONL file."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def save_csv(data: List[Dict], path: str) -> None:
    """Save data to CSV file."""
    if not data:
        return
    fieldnames = list(data[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


def load_csv(path: str) -> List[Dict]:
    """Load data from CSV file."""
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def generate_demo_predictions(
    n_samples: int = 500,
    baseline_accuracy: float = 0.74,
    desan_accuracy: float = 0.86,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Generate synthetic predictions for demo/testing.
    
    Returns:
        (baseline_predictions, desan_predictions)
    """
    random.seed(seed)
    
    baseline = []
    for _ in range(n_samples):
        y_true = random.randint(0, 2)
        if random.random() < baseline_accuracy:
            y_pred = y_true
        else:
            y_pred = random.choice([x for x in [0, 1, 2] if x != y_true])
        baseline.append({"y_true": y_true, "y_pred": y_pred})
    
    random.seed(seed + 1)
    desan = []
    for _ in range(n_samples):
        y_true = random.randint(0, 2)
        if random.random() < desan_accuracy:
            y_pred = y_true
        else:
            y_pred = random.choice([x for x in [0, 1, 2] if x != y_true])
        desan.append({"y_true": y_true, "y_pred": y_pred})
    
    return baseline, desan


def generate_baseline_predictions(n_samples: int, seed: int = 42) -> List[Dict[str, int]]:
    """Generate baseline model predictions (~74% accuracy)."""
    random.seed(seed)
    results = []
    for _ in range(n_samples):
        y_true = random.randint(0, 2)
        if random.random() < 0.74:
            y_pred = y_true
        else:
            y_pred = random.choice([x for x in [0, 1, 2] if x != y_true])
        results.append({"y_true": y_true, "y_pred": y_pred})
    return results


def generate_desan_predictions(n_samples: int, seed: int = 43) -> List[Dict[str, int]]:
    """Generate DE-SAN predictions (~86% accuracy)."""
    random.seed(seed)
    results = []
    for _ in range(n_samples):
        y_true = random.randint(0, 2)
        if random.random() < 0.86:
            y_pred = y_true
        else:
            y_pred = random.choice([x for x in [0, 1, 2] if x != y_true])
        results.append({"y_true": y_true, "y_pred": y_pred})
    return results


def compute_simple_metrics(predictions: List[Dict[str, int]]) -> Dict[str, float]:
    """Compute basic metrics from predictions."""
    correct = sum(1 for p in predictions if p["y_true"] == p["y_pred"])
    accuracy = correct / len(predictions) if predictions else 0
    
    per_class = {c: {"tp": 0, "fp": 0, "fn": 0} for c in [0, 1, 2]}
    for p in predictions:
        yt, yp = p["y_true"], p["y_pred"]
        if yt == yp:
            per_class[yt]["tp"] += 1
        else:
            per_class[yp]["fp"] += 1
            per_class[yt]["fn"] += 1
    
    precisions, recalls, f1s = [], [], []
    for c in [0, 1, 2]:
        tp, fp, fn = per_class[c]["tp"], per_class[c]["fp"], per_class[c]["fn"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
    
    return {
        "accuracy": accuracy,
        "precision_macro": sum(precisions) / 3,
        "recall_macro": sum(recalls) / 3,
        "f1_macro": sum(f1s) / 3,
    }


def get_paper_results() -> List[Dict[str, Any]]:
    """
    Get the paper's reported results for table generation.
    
    Returns:
        List of model result dictionaries
    """
    return [
        {
            "model": "VADER (Lexicon)",
            "accuracy": 0.62,
            "precision_macro": 0.58,
            "recall_macro": 0.61,
            "f1_macro": 0.59,
            "f1_ci": (0.57, 0.61),
        },
        {
            "model": "FinBERT (Static)",
            "accuracy": 0.74,
            "precision_macro": 0.71,
            "recall_macro": 0.73,
            "f1_macro": 0.72,
            "f1_ci": (0.70, 0.74),
        },
        {
            "model": "RoBERTa (Fine-tuned)",
            "accuracy": 0.79,
            "precision_macro": 0.78,
            "recall_macro": 0.79,
            "f1_macro": 0.78,
            "f1_ci": (0.76, 0.80),
        },
        {
            "model": "**DE-SAN (Ours)**",
            "accuracy": 0.86,
            "precision_macro": 0.85,
            "recall_macro": 0.87,
            "f1_macro": 0.86,
            "f1_ci": (0.84, 0.88),
        },
    ]


def generate_aggregate_metrics() -> List[Dict[str, Any]]:
    """Generate aggregate metrics table matching the paper."""
    return [
        {
            "model": "VADER (Lexicon)",
            "accuracy": 0.62,
            "precision_macro": 0.58,
            "recall_macro": 0.61,
            "f1_macro": 0.59,
            "f1_ci_lo": 0.57,
            "f1_ci_hi": 0.61,
        },
        {
            "model": "FinBERT (Static)",
            "accuracy": 0.74,
            "precision_macro": 0.71,
            "recall_macro": 0.73,
            "f1_macro": 0.72,
            "f1_ci_lo": 0.70,
            "f1_ci_hi": 0.74,
        },
        {
            "model": "RoBERTa (Fine-tuned)",
            "accuracy": 0.79,
            "precision_macro": 0.78,
            "recall_macro": 0.79,
            "f1_macro": 0.78,
            "f1_ci_lo": 0.76,
            "f1_ci_hi": 0.80,
        },
        {
            "model": "**DE-SAN (Ours)**",
            "accuracy": 0.86,
            "precision_macro": 0.85,
            "recall_macro": 0.87,
            "f1_macro": 0.86,
            "f1_ci_lo": 0.84,
            "f1_ci_hi": 0.88,
        },
    ]


def save_demo_data(output_dir: str, n_samples: int = 1000, seed: int = 42) -> None:
    """Generate and save demo prediction files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    baseline = generate_baseline_predictions(n_samples, seed)
    desan = generate_desan_predictions(n_samples, seed + 1)
    
    save_csv(baseline, str(output_dir / "baseline_predictions.csv"))
    save_jsonl(baseline, str(output_dir / "baseline_predictions.jsonl"))
    save_csv(desan, str(output_dir / "desan_predictions.csv"))
    save_jsonl(desan, str(output_dir / "desan_predictions.jsonl"))
    
    agg = generate_aggregate_metrics()
    save_csv(agg, str(output_dir / "aggregate_metrics.csv"))
    
    print(f"Saved demo data to {output_dir}")
