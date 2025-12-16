"""
Event Detection Module.

Online event clustering using MiniBatchKMeans for dynamic adapter routing.
"""

import pickle
from pathlib import Path
from typing import Optional, Union

import numpy as np
from sklearn.cluster import MiniBatchKMeans
import torch


class EventDetectionModule:
    """
    Online event detection using MiniBatchKMeans clustering.
    
    Groups incoming texts into event clusters based on their CLS embeddings.
    Supports incremental updates for streaming scenarios.
    
    Args:
        n_clusters: Number of event clusters (adapters)
        embedding_dim: Dimension of input embeddings
        batch_size: MiniBatchKMeans batch size
        random_state: Random seed for reproducibility
    """
    
    def __init__(
        self,
        n_clusters: int = 5,
        embedding_dim: int = 768,
        batch_size: int = 256,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.embedding_dim = embedding_dim
        self.kmeans = MiniBatchKMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            batch_size=batch_size,
            n_init="auto",
        )
        self.is_fitted = False
        self._sample_count = 0

    def fit_batch(self, embeddings: Union[np.ndarray, torch.Tensor]) -> None:
        """
        Update clustering model with a new batch of embeddings.
        
        Args:
            embeddings: [batch_size, embedding_dim]
        """
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.detach().cpu().numpy()
        
        self.kmeans.partial_fit(embeddings)
        self.is_fitted = True
        self._sample_count += len(embeddings)

    def predict(self, embeddings: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Predict cluster IDs for input embeddings.
        
        Args:
            embeddings: [batch_size, embedding_dim]
            
        Returns:
            Array of cluster IDs [batch_size]
        """
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.detach().cpu().numpy()
        
        if not self.is_fitted:
            # Auto-fit on first batch
            self.fit_batch(embeddings)
        
        return self.kmeans.predict(embeddings)

    def fit_predict(self, embeddings: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Fit on batch and return predictions."""
        self.fit_batch(embeddings)
        return self.predict(embeddings)

    def get_cluster_centers(self) -> np.ndarray:
        """Return cluster centroids."""
        if not self.is_fitted:
            raise ValueError("Module not fitted yet")
        return self.kmeans.cluster_centers_

    def save(self, path: Union[str, Path]) -> None:
        """Save detector to pickle file."""
        with open(path, "wb") as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "EventDetectionModule":
        """Load detector from pickle file."""
        with open(path, "rb") as f:
            return pickle.load(f)
    
    @property
    def sample_count(self) -> int:
        """Number of samples seen during training."""
        return self._sample_count
