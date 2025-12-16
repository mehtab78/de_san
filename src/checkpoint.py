"""
Checkpoint utilities for saving/loading DE-SAN models.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Union

import torch


def save_checkpoint(
    model,
    detector,
    optimizer: Optional[torch.optim.Optimizer],get_sinusoidal_encoding
    epoch: int,
    metrics: Dict[str, float],
    save_dir: Union[str, Path],
    prefix: str = "desan",
) -> Dict[str, Path]:
    """
    Save model, cluster detector, optimizer state, and metrics.
    
    Args:
        model: Trained DE-SAN model
        detector: Event detection module
        optimizer: Optional optimizer state
        epoch: Current epoch number
        metrics: Dictionary of metrics (loss, accuracy, etc.)
        save_dir: Directory to save checkpoints
        prefix: Filename prefix
        
    Returns:
        Dictionary of saved file paths
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    paths = {}
    
    # Save model state
    model_path = save_dir / f"{prefix}_epoch{epoch}_model.pt"
    torch.save(model.state_dict(), model_path)
    paths["model"] = model_path
    print(f"Saved model to {model_path}")
    
    # Save cluster detector
    cluster_path = save_dir / f"{prefix}_epoch{epoch}_cluster.pkl"
    with open(cluster_path, "wb") as f:
        pickle.dump(detector, f)
    paths["cluster"] = cluster_path
    print(f"Saved cluster detector to {cluster_path}")
    
    # Save optimizer state if provided
    if optimizer is not None:
        opt_path = save_dir / f"{prefix}_epoch{epoch}_optimizer.pt"
        torch.save(optimizer.state_dict(), opt_path)
        paths["optimizer"] = opt_path
        print(f"Saved optimizer to {opt_path}")
    
    # Save metadata
    meta = {
        "epoch": epoch,
        "metrics": metrics,
        "model_path": str(model_path),
        "cluster_path": str(cluster_path),
    }
    meta_path = save_dir / f"{prefix}_epoch{epoch}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    paths["meta"] = meta_path
    print(f"Saved metadata to {meta_path}")
    
    return paths


def load_checkpoint(
    model_path: Union[str, Path],
    cluster_path: Union[str, Path],
    num_classes: int = 3,
    num_events: int = 5,
    device: str = "cpu",
):
    """
    Load model and cluster detector from checkpoint.
    
    Returns:
        Tuple of (model, detector)
    """
    from .model import DESANModel
    
    model = DESANModel(num_classes=num_classes, num_events=num_events)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print(f"Loaded model from {model_path}")
    
    with open(cluster_path, "rb") as f:
        detector = pickle.load(f)
    print(f"Loaded cluster detector from {cluster_path}")
    
    return model, detector


def get_latest_checkpoint(
    checkpoint_dir: Union[str, Path], 
    prefix: str = "desan",
) -> Optional[Dict[str, Any]]:
    """
    Find the latest checkpoint in a directory.
    
    Returns:
        Dictionary with paths and epoch, or None if not found
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None
    
    model_files = sorted(checkpoint_dir.glob(f"{prefix}_epoch*_model.pt"))
    if not model_files:
        return None
    
    latest_model = model_files[-1]
    epoch_str = latest_model.stem.split("_epoch")[1].split("_")[0]
    epoch = int(epoch_str)
    
    return {
        "model": latest_model,
        "cluster": checkpoint_dir / f"{prefix}_epoch{epoch_str}_cluster.pkl",
        "optimizer": checkpoint_dir / f"{prefix}_epoch{epoch_str}_optimizer.pt",
        "meta": checkpoint_dir / f"{prefix}_epoch{epoch_str}_meta.json",
        "epoch": epoch,
    }


def load_latest_checkpoint(
    checkpoint_dir: Union[str, Path],
    prefix: str = "desan",
    num_classes: int = 3,
    num_events: int = 5,
    device: str = "cpu",
):
    """
    Load the latest checkpoint from a directory.
    
    Returns:
        Tuple of (model, detector, epoch) or (None, None, 0) if not found
    """
    latest = get_latest_checkpoint(checkpoint_dir, prefix)
    if latest is None:
        return None, None, 0
    
    model, detector = load_checkpoint(
        latest["model"],
        latest["cluster"],
        num_classes=num_classes,
        num_events=num_events,
        device=device,
    )
    return model, detector, latest["epoch"]
