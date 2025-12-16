"""
Attention Visualization Module for DE-SAN.

Extract and visualize attention weights to analyze model behavior.
"""

import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import torch
from transformers import RobertaTokenizer

from .model import DESANModel
from .cluster import EventDetectionModule
from .preprocess import preprocess


def extract_attention(
    text: str,
    model: DESANModel,
    detector: EventDetectionModule,
    tokenizer: RobertaTokenizer,
    device: str = "cpu",
    layer: int = -1,
    head: Optional[int] = None,
) -> Tuple[List[str], np.ndarray, int]:
    """
    Extract attention weights for a text.
    
    Args:
        text: Input text
        model: DE-SAN model
        detector: Event detector
        tokenizer: Tokenizer
        device: Device
        layer: Transformer layer index
        head: Specific attention head (None = average)
        
    Returns:
        (tokens, attention_matrix, event_cluster_id)
    """
    cleaned = preprocess(text)
    enc = tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model.base_model(
            input_ids,
            attention_mask,
            output_attentions=True,
        )
        cls_emb = outputs.last_hidden_state[:, 0, :]
        event_id = int(detector.predict(cls_emb.cpu())[0])
        
        # Get attention from specified layer
        attn = outputs.attentions[layer]  # [1, heads, seq, seq]
        if head is not None:
            attn = attn[:, head, :, :]
        else:
            attn = attn.mean(dim=1)  # Average over heads
        
        attn_np = attn.squeeze(0).cpu().numpy()
    
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
    return tokens, attn_np, event_id


def get_cls_attention(attn: np.ndarray) -> np.ndarray:
    """Get attention weights from CLS token to all other tokens."""
    return attn[0, :]


def save_attention_data(
    tokens: List[str],
    attn_cls: np.ndarray,
    event_id: int,
    path: str,
    text: str = "",
) -> None:
    """Save attention data to JSON."""
    data = {
        "text": text,
        "tokens": tokens,
        "attention_cls": attn_cls.tolist(),
        "event_cluster": event_id,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def plot_attention(
    tokens: List[str],
    attn_cls: np.ndarray,
    title: str = "",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 4),
) -> None:
    """
    Plot attention weights as a bar chart.
    
    Args:
        tokens: List of tokens
        attn_cls: Attention weights from CLS
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return
    
    fig, ax = plt.subplots(figsize=figsize)
    x = range(len(tokens))
    ax.bar(x, attn_cls, color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Attention Weight")
    ax.set_title(title or "CLS Attention to Tokens")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def analyze_text(
    text: str,
    model: DESANModel,
    detector: EventDetectionModule,
    tokenizer: RobertaTokenizer = None,
    device: str = "cpu",
    output_dir: str = None,
) -> Dict[str, Any]:
    """
    Full attention analysis for a text.
    
    Args:
        text: Input text
        model: DE-SAN model
        detector: Event detector
        tokenizer: Optional tokenizer
        device: Device
        output_dir: Optional directory to save outputs
        
    Returns:
        Analysis results dictionary
    """
    if tokenizer is None:
        tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    
    tokens, attn, event_id = extract_attention(
        text, model, detector, tokenizer, device
    )
    attn_cls = get_cls_attention(attn)
    
    # Find top attended tokens
    top_k = 5
    top_indices = np.argsort(attn_cls)[-top_k:][::-1]
    top_tokens = [(tokens[i], float(attn_cls[i])) for i in top_indices]
    
    result = {
        "text": text,
        "event_cluster": event_id,
        "top_attended_tokens": top_tokens,
        "tokens": tokens,
        "attention_weights": attn_cls.tolist(),
    }
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        save_attention_data(
            tokens, attn_cls, event_id,
            str(output_dir / "attention.json"),
            text,
        )
        plot_attention(
            tokens, attn_cls,
            title=f"Event Cluster {event_id}: {text[:50]}...",
            save_path=str(output_dir / "attention.png"),
        )
    
    return result
