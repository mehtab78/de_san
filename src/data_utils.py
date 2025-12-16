"""
Data loading utilities for crypto-sentiment datasets.
Supports CSV, JSONL, and temporal splits.
"""

import csv
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union
from datetime import datetime

import torch
from torch.utils.data import Dataset


class CryptoSentimentDataset(Dataset):
    """
    Dataset for crypto sentiment texts with labels.
    Supports temporal splits for reproducibility.
    """
    
    LABEL_MAP = {
        "negative": 0, "neutral": 1, "positive": 2,
        "neg": 0, "neu": 1, "pos": 2,
        "0": 0, "1": 1, "2": 2,
    }
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer,
        max_length: int = 128,
        text_field: str = "text",
        label_field: str = "label",
        timestamp_field: Optional[str] = "timestamp",
        split: Optional[str] = None,
        split_date: Optional[str] = None,
    ):
        """
        Args:
            data_path: Path to CSV or JSONL file
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            text_field: Name of text column/field
            label_field: Name of label column/field
            timestamp_field: Optional timestamp field for temporal splits
            split: 'train', 'val', or 'test'
            split_date: Date cutoff for splits (ISO format)
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_field = text_field
        self.label_field = label_field
        
        self.data = self._load_data(Path(data_path))
        
        if timestamp_field and split and split_date:
            self.data = self._apply_temporal_split(
                self.data, timestamp_field, split, split_date
            )
        
        print(f"Loaded {len(self.data)} samples (split={split})")
    
    def _load_data(self, path: Path) -> List[Dict[str, Any]]:
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                return [json.loads(line) for line in f]
        elif path.suffix == ".csv":
            with path.open("r", newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f))
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")
    
    def _apply_temporal_split(
        self,
        data: List[Dict],
        ts_field: str,
        split: str,get_sinusoidal_encoding
        split_date: str,
    ) -> List[Dict]:
        cutoff = datetime.fromisoformat(split_date)
        filtered = []
        
        for row in data:
            ts_str = row.get(ts_field)
            if not ts_str:
                continue
            try:
                ts = datetime.fromisoformat(ts_str)
                if split == "train" and ts < cutoff:
                    filtered.append(row)
                elif split in ["val", "test"] and ts >= cutoff:
                    filtered.append(row)
            except (ValueError, TypeError):
                continue
        
        return filtered
    
    def _get_label(self, raw: Any) -> int:
        if isinstance(raw, int):
            return raw
        if isinstance(raw, str):
            return self.LABEL_MAP.get(raw.lower(), 1)
        return 1
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.data[idx]
        text = str(row.get(self.text_field, ""))
        label = self._get_label(row.get(self.label_field, 1))
        
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_from_csv(
    path: Union[str, Path],
    text_col: str = "text",
    label_col: str = "label",
) -> Tuple[List[str], List[int]]:
    """Load texts and labels from CSV."""
    texts, labels = [], []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row[text_col])
            labels.append(int(row[label_col]))
    return texts, labels


def load_from_jsonl(
    path: Union[str, Path],
    text_field: str = "text",
    label_field: str = "label",
) -> Tuple[List[str], List[int]]:
    """Load texts and labels from JSONL."""
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj[text_field])
            labels.append(int(obj[label_field]))
    return texts, labels


def save_predictions(
    texts: List[str],
    y_true: List[int],
    y_pred: List[int],
    output_path: Union[str, Path],
    format: str = "csv",
) -> None:
    """Save predictions to file."""
    output_path = Path(output_path)
    
    if format == "csv":
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["text", "y_true", "y_pred"])
            for t, yt, yp in zip(texts, y_true, y_pred):
                writer.writerow([t, yt, yp])
    elif format == "jsonl":
        with output_path.open("w", encoding="utf-8") as f:
            for t, yt, yp in zip(texts, y_true, y_pred):
                f.write(json.dumps({"text": t, "y_true": yt, "y_pred": yp}) + "\n")
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    print(f"Saved {len(texts)} predictions to {output_path}")
