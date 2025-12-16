"""
DE-SAN: Dynamic Event-Aware Sentiment Adaptation Network

A framework for cryptocurrency sentiment analysis that adapts to emerging events
using lightweight adapter layers and online event clustering.
"""

from .model import DESANModel, AdapterLayer
from .cluster import EventDetectionModule
from .dataset import MockCryptoDataset, CryptoSentimentDataset
from .preprocess import preprocess, preprocess_batch
from .train import Trainer, train_desan
from .inference import DESANPredictor
from .eval import Evaluator, generate_results_table
from .checkpoint import save_checkpoint, load_checkpoint, get_latest_checkpoint
from .data_utils import load_from_csv, load_from_jsonl, save_predictions

__version__ = "1.0.0"
__author__ = "DE-SAN Research Team"

__all__ = [
    # Model
    "DESANModel",
    "AdapterLayer",
    # Clustering
    "EventDetectionModule",
    # Datasets
    "MockCryptoDataset",
    "CryptoSentimentDataset",
    # Preprocessing
    "preprocess",
    "preprocess_batch",
    # Training
    "Trainer",
    "train_desan",
    # Inference
    "DESANPredictor",
    # Evaluation
    "Evaluator",
    "generate_results_table",
    # Checkpoints
    "save_checkpoint",
    "load_checkpoint",
    "get_latest_checkpoint",
    # Data utils
    "load_from_csv",
    "load_from_jsonl",
    "save_predictions",
]
