"""
Evaluation Module for DE-SAN.

Includes bootstrap confidence intervals and McNemar's test.
"""

import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Callable, Any

import numpy as np
from sklearn import metrics
from scipy.stats import binomtest


class Evaluator:
    """
    Evaluation utilities for sentiment classification.
    
    Provides metrics computation, bootstrap CIs, and statistical tests.
    """
    
    LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
    
    @staticmethod
    def compute_metrics(
        y_true: Sequence[int],
        y_pred: Sequence[int],
    ) -> Dict[str, float]:
        """Compute standard classification metrics."""
        labels = sorted(set(y_true))
        return {
            "accuracy": metrics.accuracy_score(y_true, y_pred),
            "precision_macro": metrics.precision_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            ),
            "recall_macro": metrics.recall_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            ),
            "f1_macro": metrics.f1_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            ),
        }
    
    @staticmethod
    def bootstrap_ci(
        y_true: Sequence[int],
        y_pred: Sequence[int],
        metric_fn: Callable = None,
        n_boot: int = 2000,
        seed: int = 42,
        alpha: float = 0.05,
    ) -> Tuple[float, float, float]:
        """
        Compute bootstrap confidence interval for a metric.
        
        Returns:
            (point_estimate, lower_bound, upper_bound)
        """
        if metric_fn is None:
            metric_fn = metrics.f1_score
        
        rng = np.random.default_rng(seed)
        n = len(y_true)
        boot_stats = np.empty(n_boot, dtype=float)
        
        for i in range(n_boot):
            idx = rng.integers(0, n, size=n)
            y_t = [y_true[j] for j in idx]
            y_p = [y_pred[j] for j in idx]
            boot_stats[i] = metric_fn(y_t, y_p)
        
        point = metric_fn(y_true, y_pred)
        lower = float(np.percentile(boot_stats, 100 * (alpha / 2)))
        upper = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))
        
        return point, lower, upper
    
    @staticmethod
    def mcnemar_test(
        y_true: Sequence[int],
        y_pred_a: Sequence[int],
        y_pred_b: Sequence[int],
    ) -> Dict[str, float]:
        """
        McNemar's test for comparing two classifiers.
        
        Tests whether the disagreement between classifiers is significant.
        
        Returns:
            Dictionary with n01, n10, statistic, and p-value
        """
        if not (len(y_true) == len(y_pred_a) == len(y_pred_b)):
            raise ValueError("All arrays must have same length")
        
        n01 = 0  # A wrong, B correct
        n10 = 0  # A correct, B wrong
        
        for yt, a, b in zip(y_true, y_pred_a, y_pred_b):
            a_ok = yt == a
            b_ok = yt == b
            if a_ok and not b_ok:
                n10 += 1
            elif b_ok and not a_ok:
                n01 += 1
        
        n = n01 + n10
        p_value = 1.0
        if n > 0:
            p_value = binomtest(
                k=min(n01, n10), n=n, p=0.5, alternative="two-sided"
            ).pvalue
        
        return {
            "n01": n01,
            "n10": n10,
            "statistic": abs(n01 - n10),
            "p_value": p_value,
        }
    
    @classmethod
    def evaluate_predictions(
        cls,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        n_bootstrap: int = 2000,
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """Full evaluation with metrics and CIs."""
        base_metrics = cls.compute_metrics(y_true, y_pred)
        f1_point, f1_lo, f1_hi = cls.bootstrap_ci(
            y_true, y_pred, 
            metric_fn=metrics.f1_score,
            n_boot=n_bootstrap,
            alpha=alpha,
        )
        
        return {
            **base_metrics,
            "f1_ci": (f1_lo, f1_hi),
            "n_samples": len(y_true),
        }
    
    @staticmethod
    def read_predictions(path: str) -> Tuple[List[int], List[int]]:
        """Read y_true and y_pred from CSV or JSONL file."""
        y_true, y_pred = [], []
        path = Path(path)
        
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    y_true.append(int(obj["y_true"]))
                    y_pred.append(int(obj["y_pred"]))
        else:
            with path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    y_true.append(int(row["y_true"]))
                    y_pred.append(int(row["y_pred"]))
        
        return y_true, y_pred
    
    @staticmethod
    def save_metrics(
        metrics_dict: Dict[str, Any],
        path: str,
        model_name: str = "DE-SAN",
    ) -> None:
        """Save metrics to JSON file."""
        output = {
            "model": model_name,
            **metrics_dict,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)


def generate_results_table(
    results: List[Dict[str, Any]],
    output_path: str = None,
) -> str:
    """
    Generate markdown table from evaluation results.
    
    Args:
        results: List of result dictionaries with model metrics
        output_path: Optional path to save markdown file
        
    Returns:
        Markdown table string
    """
    header = [
        "Model",
        "Accuracy",
        "Precision (Macro)",
        "Recall (Macro)",
        "F1 (Macro)",
        "F1 95% CI",
    ]
    
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join([":---", ":---:", ":---:", ":---:", ":---:", ":---:"]) + "|",
    ]
    
    for row in results:
        f1 = row.get("f1_macro", 0.0)
        f1_ci = row.get("f1_ci", (f1, f1))
        
        lines.append(
            "| " + " | ".join([
                row.get("model", ""),
                f"{row.get('accuracy', 0.0):.4f}",
                f"{row.get('precision_macro', 0.0):.4f}",
                f"{row.get('recall_macro', 0.0):.4f}",
                f"{f1:.4f}",
                f"({f1_ci[0]:.4f}, {f1_ci[1]:.4f})",
            ]) + " |"
        )
    
    table = "\n".join(lines)
    
    if output_path:
        Path(output_path).write_text(table + "\n", encoding="utf-8")
    
    return table
