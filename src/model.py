"""
DE-SAN Model Architecture.

Dynamic Event-Aware Sentiment Adaptation Network with adapter layers
for event-specific sentiment classification.
"""

import torch
import torch.nn as nn
from transformers import RobertaModel
from typing import Optional


class AdapterLayer(nn.Module):
    """
    Bottleneck adapter layer (Houlsby et al., 2019).
    
    Projects input to a lower-dimensional space, applies activation,
    then projects back with a residual connection.
    """
    
    def __init__(self, input_dim: int, reduction_factor: int = 16):
        super().__init__()
        bottleneck_dim = input_dim // reduction_factor
        self.down_project = nn.Linear(input_dim, bottleneck_dim)
        self.activation = nn.GELU()
        self.up_project = nn.Linear(bottleneck_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        down = self.down_project(x)
        activated = self.activation(down)
        up = self.up_project(activated)
        return x + up  # Residual connection


class DESANModel(nn.Module):
    """
    Dynamic Event-Aware Sentiment Adaptation Network (DE-SAN).
    
    Wraps a frozen RoBERTa backbone with event-specific adapter layers
    that are dynamically selected based on detected event clusters.
    
    Args:
        pretrained_model_name: HuggingFace model identifier
        num_classes: Number of sentiment classes (default: 3 for neg/neu/pos)
        num_events: Number of event clusters/adapters
        reduction_factor: Adapter bottleneck reduction factor
    """
    
    def __init__(
        self,
        pretrained_model_name: str = "roberta-base",
        num_classes: int = 3,
        num_events: int = 5,
        reduction_factor: int = 16,
    ):
        super().__init__()
        self.base_model = RobertaModel.from_pretrained(pretrained_model_name)
        self.num_events = num_events
        self.num_classes = num_classes
        
        # Freeze base model parameters
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        hidden_size = self.base_model.config.hidden_size
        
        # Create event-specific adapters
        self.adapters = nn.ModuleList([
            AdapterLayer(hidden_size, reduction_factor) 
            for _ in range(num_events)
        ])
        
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        event_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass with event-conditioned adapter routing.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            event_ids: Event cluster IDs [batch_size]
            
        Returns:
            Logits [batch_size, num_classes]
        """
        # Get base embeddings
        outputs = self.base_model(
            input_ids=input_ids, 
            attention_mask=attention_mask
        )
        sequence_output = outputs.last_hidden_state
        
        # Apply event-specific adapters
        final_output = torch.zeros_like(sequence_output)
        
        for eid in torch.unique(event_ids):
            mask = event_ids == eid
            if mask.sum() == 0:
                continue
            
            event_input = sequence_output[mask]
            adapter_out = self.adapters[int(eid.item())](event_input)
            final_output[mask] = adapter_out
        
        # CLS token pooling
        cls_output = final_output[:, 0, :]
        
        # Classification
        logits = self.classifier(cls_output)
        return logits
    
    def get_cls_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Extract CLS embeddings for clustering/routing."""
        with torch.no_grad():
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            return outputs.last_hidden_state[:, 0, :]
    
    def get_trainable_params(self) -> int:
        """Return count of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_adapter_size_mb(self) -> float:
        """Return adapter memory footprint in MB."""
        adapter_params = sum(
            p.numel() for adapter in self.adapters 
            for p in adapter.parameters()
        )
        return (adapter_params * 4) / (1024 * 1024)  # 4 bytes per float32
