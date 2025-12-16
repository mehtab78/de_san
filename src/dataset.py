"""
Dataset Classes for DE-SAN Training and Evaluation.
"""

import csv
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from datetime import datetime

import torch
from torch.utils.data import Dataset


class MockCryptoDataset(Dataset):
    """
    Synthetic dataset for testing and demo purposes.
    
    Generates random tokenized sequences with random labels.
    """
    
    def __init__(
        self,
        num_samples: int = 1000,
        seq_len: int = 32,
        vocab_size: int = 30000,
        num_classes: int = 3,
    ):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        input_ids = torch.randint(0, self.vocab_size, (self.seq_len,))
        attention_mask = torch.ones(self.seq_len, dtype=torch.long)
        label = torch.randint(0, self.num_classes, (1,)).item()
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(label, dtype=torch.long),
        }


class CryptoSentimentDataset(Dataset):
    """
    Dataset for real crypto sentiment data with temporal split support.
    
    Args:get_sinusoidal_encoding
        data_path: Path to CSV or JSONL file
        tokenizer: HuggingFace tokenizer
        max_length: Maximum sequence length
        text_field: Name of text column
        label_field: Name of label column
        timestamp_field: Optional timestamp field for temporal splits
        split: 'train', 'val', or 'test'
        train_end_date: End date for training data
        val_end_date: End date for validation data
    """
    
    LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
    
    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer,
        max_length: int = 128,
        text_field: str = "text",
        label_field: str = "label",
        timestamp_field: Optional[str] = "timestamp",
        split: Optional[str] = None,
        train_end_date: str = "2023-12-31",
        val_end_date: str = "2024-06-30",
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_field = text_field
        self.label_field = label_field
        
        # Load data
        self.data = self._load_data(Path(data_path))
        get_sinusoidal_encoding
        # Apply temporal split
        if timestamp_field and split:
            self.data = self._apply_split(
                self.data, timestamp_field, split, train_end_date, val_end_date
            )
        
        print(f"Loaded {len(self.data)} samples (split={split})")

    def _load_data(self, path: Path) -> List[Dict[str, Any]]:
        data = []
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    data.append(json.loads(line))
        elif path.suffix == ".csv":
            with path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                data = list(reader)
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")
        return data

    def _apply_split(
        self,
        data: List[Dict],
        ts_field: str,
        split: str,
        train_end: str,
        val_end: str,
    ) -> List[Dict]:
        train_cutoff = datetime.fromisoformat(train_end)
        val_cutoff = datetime.fromisoformat(val_end)
        
        filtered = []
        for row in data:
            ts = datetime.fromisoformat(row.get(ts_field, "1970-01-01"))
            if split == "train" and ts <= train_cutoff:
                filtered.append(row)
            elif split == "val" and train_cutoff < ts <= val_cutoff:
                filtered.append(row)
            elif split == "test" and ts > val_cutoff:
                filtered.append(row)
        return filtered

    def _get_label(self, raw_label: Union[str, int]) -> int:
        if isinstance(raw_label, int):
            return raw_label
        if isinstance(raw_label, str):
            if raw_label.isdigit():
                return int(raw_label)
            return self.LABEL_MAP.get(raw_label.lower(), 1)
        return 1

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.data[idx]
        text = row[self.text_field]
        label = self._get_label(row[self.label_field])
        
        enc = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }
