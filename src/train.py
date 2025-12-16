"""
Training Module for DE-SAN.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .model import DESANModel
from .cluster import EventDetectionModule
from .dataset import MockCryptoDataset


class Trainer:
    """
    DE-SAN Trainer with event-aware adapter training.
    
    Args:
        model: DESANModel instance
        detector: EventDetectionModule instance
        optimizer: PyTorch optimizer
        criterion: Loss function
        device: Training device
    """
    
    def __init__(
        self,
        model: DESANModel,
        detector: EventDetectionModule,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module = None,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.detector = detector
        self.optimizer = optimizer
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.device = device
        self.history: Dict[str, list] = {"train_loss": [], "train_acc": []}
    
    def train_epoch(
        self,
        dataloader: DataLoader,
        use_mean_pool: bool = False,
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(dataloader, desc="Training")
        for batch in pbar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Get embeddings for routing
            with torch.no_grad():
                base_out = self.model.base_model(input_ids, attention_mask)
                if use_mean_pool:
                    emb = base_out.last_hidden_state.mean(dim=1)
                else:
                    emb = base_out.last_hidden_state[:, 0, :]
            
            # Route to event clusters
            event_ids = torch.tensor(
                self.detector.predict(emb), 
                device=self.device
            )
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(input_ids, attention_mask, event_ids)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        metrics = {
            "loss": total_loss / len(dataloader),
            "accuracy": correct / total if total > 0 else 0.0,
        }
        
        self.history["train_loss"].append(metrics["loss"])
        self.history["train_acc"].append(metrics["accuracy"])
        
        return metrics
    
    def train(
        self,
        dataloader: DataLoader,
        epochs: int,
        use_mean_pool: bool = False,
        callback: Optional[Callable[[int, Dict], None]] = None,
    ) -> Dict[str, list]:
        """Full training loop."""
        for epoch in range(epochs):
            print(f"\n=== Epoch {epoch + 1}/{epochs} ===")
            metrics = self.train_epoch(dataloader, use_mean_pool)
            print(f"Loss: {metrics['loss']:.4f}, Accuracy: {metrics['accuracy']:.4f}")
            
            if callback:
                callback(epoch, metrics)
        
        return self.history
    
    def save_checkpoint(
        self,
        save_dir: Path,
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        """Save model and detector checkpoint."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = save_dir / f"desan_epoch{epoch}_model.pt"
        torch.save(self.model.state_dict(), model_path)
        
        # Save detector
        detector_path = save_dir / f"desan_epoch{epoch}_cluster.pkl"
        self.detector.save(detector_path)
        
        # Save metadata
        meta = {
            "epoch": epoch,
            "metrics": metrics,
            "model_path": str(model_path),
            "detector_path": str(detector_path),
        }
        meta_path = save_dir / f"desan_epoch{epoch}_meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        
        print(f"Saved checkpoint to {save_dir}")


def train_desan(
    batch_size: int = 8,
    epochs: int = 2,
    learning_rate: float = 1e-4,
    num_events: int = 5,
    num_samples: int = 100,
    device: str = None,
) -> Trainer:
    """
    Train DE-SAN model with default configuration.
    
    Returns trained Trainer instance.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Training on: {device}")
    
    # Reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Initialize components
    dataset = MockCryptoDataset(num_samples=num_samples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = DESANModel(num_classes=3, num_events=num_events)
    detector = EventDetectionModule(n_clusters=num_events)
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
    )
    
    trainer = Trainer(model, detector, optimizer, device=device)
    trainer.train(dataloader, epochs)
    
    print("\nTraining complete!")
    print(f"Trainable parameters: {model.get_trainable_params():,}")
    print(f"Adapter size: {model.get_adapter_size_mb():.2f} MB")
    
    return trainer
