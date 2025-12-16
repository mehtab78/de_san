"""
Ablation Study Module for DE-SAN.

Systematically varies hyperparameters and logs results.
"""

import csv
import itertools
from pathlib import Path
from typing import Dict, List, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import DESANModel, AdapterLayer
from .cluster import EventDetectionModule
from .dataset import MockCryptoDataset


def run_single_ablation(
    num_events: int,
    reduction_factor: int,
    use_mean_pool: bool,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    num_samples: int,
    device: str,
) -> Dict[str, Any]:
    """Run a single ablation configuration."""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Build model
    model = DESANModel(num_classes=3, num_events=num_events)
    hidden_size = model.base_model.config.hidden_size
    
    # Replace adapters with custom reduction factor
    model.adapters = nn.ModuleList([
        AdapterLayer(hidden_size, reduction_factor=reduction_factor)
        for _ in range(num_events)
    ])
    model.to(device)
    model.train()
    
    detector = EventDetectionModule(n_clusters=num_events)
    dataset = MockCryptoDataset(num_samples=num_samples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
    )
    criterion = nn.CrossEntropyLoss()
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    for _ in range(epochs):
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            with torch.no_grad():
                base_out = model.base_model(input_ids, attention_mask)
                if use_mean_pool:
                    emb = base_out.last_hidden_state.mean(dim=1)
                else:
                    emb = base_out.last_hidden_state[:, 0, :]
            
            event_ids = torch.tensor(detector.predict(emb), device=device)
            
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask, event_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    n_batches = len(dataloader) * epochs
    return {
        "num_events": num_events,
        "reduction_factor": reduction_factor,
        "pooling": "mean" if use_mean_pool else "cls",
        "epochs": epochs,
        "accuracy": correct / total if total > 0 else 0.0,
        "avg_loss": total_loss / n_batches if n_batches > 0 else 0.0,
        "adapter_size_mb": model.get_adapter_size_mb(),
    }


def run_ablation_study(
    k_values: List[int] = [3, 5, 8],
    reduction_values: List[int] = [8, 16, 32],
    pooling_values: List[str] = ["cls", "mean"],
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    num_samples: int = 200,
    device: str = None,
    output_path: str = None,
) -> List[Dict[str, Any]]:
    """
    Run full ablation study over hyperparameter grid.
    
    Args:
        k_values: Number of event clusters to try
        reduction_values: Adapter reduction factors to try
        pooling_values: Pooling methods ('cls' or 'mean')
        epochs: Training epochs per config
        batch_size: Batch size
        learning_rate: Learning rate
        num_samples: Number of synthetic samples
        device: Training device
        output_path: Optional CSV path for results
        
    Returns:
        List of result dictionaries
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    pool_map = {"cls": False, "mean": True}
    pool_bools = [pool_map[p] for p in pooling_values]
    
    combos = list(itertools.product(k_values, reduction_values, pool_bools))
    results = []
    
    print(f"Running {len(combos)} ablation configurations...")
    
    for k, rf, mp in tqdm(combos, desc="Ablation"):
        result = run_single_ablation(
            num_events=k,
            reduction_factor=rf,
            use_mean_pool=mp,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            num_samples=num_samples,
            device=device,
        )
        results.append(result)
        print(f"k={k}, rf={rf}, pool={'mean' if mp else 'cls'} "
              f"-> acc={result['accuracy']:.4f}")
    
    if output_path:
        save_ablation_results(results, output_path)
    
    return results


def save_ablation_results(
    results: List[Dict[str, Any]],
    path: str,
) -> None:
    """Save ablation results to CSV."""
    if not results:
        return
    
    fieldnames = list(results[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"Saved ablation results to {path}")
