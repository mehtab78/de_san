"""
Inference Module for DE-SAN.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Union

import torch
from transformers import RobertaTokenizer

from .model import DESANModel
from .cluster import EventDetectionModule
from .preprocess import preprocess_batch


LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


class DESANPredictor:
    """
    DE-SAN inference wrapper for easy prediction.
    
    Args:
        model: Trained DESANModel
        detector: Trained EventDetectionModule
        tokenizer: HuggingFace tokenizer
        device: Inference device
        max_length: Maximum sequence length
    """
    
    def __init__(
        self,
        model: DESANModel,
        detector: EventDetectionModule,
        tokenizer: RobertaTokenizer = None,
        device: str = "cpu",
        max_length: int = 128,
    ):
        self.model = model.to(device)
        self.model.eval()
        self.detector = detector
        self.tokenizer = tokenizer or RobertaTokenizer.from_pretrained("roberta-base")
        self.device = device
        self.max_length = max_length
    
    @classmethod
    def from_checkpoint(
        cls,
        model_path: Union[str, Path],
        detector_path: Union[str, Path],
        num_classes: int = 3,
        num_events: int = 5,
        device: str = "cpu",
    ) -> "DESANPredictor":
        """Load predictor from checkpoint files."""
        model = DESANModel(num_classes=num_classes, num_events=num_events)
        model.load_state_dict(torch.load(model_path, map_location=device))
        
        detector = EventDetectionModule.load(detector_path)
        tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
        
        return cls(model, detector, tokenizer, device)
    
    @torch.no_grad()
    def predict(
        self,
        texts: Union[str, List[str]],
        return_probs: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Predict sentiment for input texts.
        
        Args:
            texts: Single text or list of texts
            return_probs: Whether to include class probabilities
            
        Returns:
            List of prediction dictionaries
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Preprocess
        cleaned = preprocess_batch(texts)
        
        # Tokenize
        enc = self.tokenizer(
            cleaned,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        
        # Get embeddings for routing
        cls_emb = self.model.get_cls_embeddings(input_ids, attention_mask)
        
        # Route to event clusters
        event_ids = self.detector.predict(cls_emb.cpu())
        event_ids_tensor = torch.tensor(event_ids, device=self.device)
        
        # Forward pass
        logits = self.model(input_ids, attention_mask, event_ids_tensor)
        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1).cpu().tolist()
        
        # Format results
        results = []
        for i, (text, pred, ev) in enumerate(zip(texts, preds, event_ids)):
            result = {
                "text": text,
                "label": LABEL_MAP[pred],
                "label_id": pred,
                "event_cluster": int(ev),
                "confidence": float(probs[i, pred].cpu()),
            }
            if return_probs:
                result["probs"] = {
                    LABEL_MAP[j]: float(probs[i, j].cpu())
                    for j in range(len(LABEL_MAP))
                }
            results.append(result)
        
        return results
    
    def predict_single(self, text: str) -> Dict[str, Any]:
        """Predict sentiment for a single text."""
        return self.predict([text])[0]
