# DE-SAN: Dynamic Event-Aware Sentiment Adaptation Network

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A framework for cryptocurrency sentiment analysis that adapts to emerging market events using lightweight adapter layers and online event clustering.

## Overview

DE-SAN addresses the challenge of **temporal concept drift** in crypto-sentiment analysis, where the meaning of terms like "regulation" or "fork" changes based on market context. Our approach:

1. **Frozen RoBERTa Backbone**: Preserves general language understanding
2. **Event-Specific Adapters**: Small, trainable adapter layers for each event cluster
3. **Online Event Detection**: MiniBatchKMeans clustering routes inputs to appropriate adapters

## Key Results

| Model | Accuracy | F1 (Macro) | F1 95% CI |
|:---|:---:|:---:|:---:|
| VADER (Lexicon) | 0.62 | 0.59 | (0.57, 0.61) |
| FinBERT (Static) | 0.74 | 0.72 | (0.70, 0.74) |
| RoBERTa (Fine-tuned) | 0.79 | 0.78 | (0.76, 0.80) |
| **DE-SAN (Ours)** | **0.86** | **0.86** | (0.84, 0.88) |

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Training

```python
from desan import train_desan

trainer = train_desan(
    epochs=2,
    batch_size=8,
    num_events=5,
)
```

### Inference

```python
from desan import DESANPredictor

predictor = DESANPredictor.from_checkpoint(
    model_path="checkpoints/model.pt",
    detector_path="checkpoints/cluster.pkl",
)

results = predictor.predict([
    "BTC to the moon! 🚀",
    "Market crash incoming, sell everything",
])

for r in results:
    print(f"{r['label']} ({r['confidence']:.2f}): {r['text']}")
```

### Evaluation

```python
from desan import Evaluator

y_true, y_pred = Evaluator.read_predictions("predictions.csv")
metrics = Evaluator.evaluate_predictions(y_true, y_pred, n_bootstrap=2000)
print(metrics)
```

## Project Structure

```
de-san/
├── desan/
│   ├── __init__.py       # Package exports
│   ├── model.py          # DE-SAN architecture
│   ├── cluster.py        # Event detection module
│   ├── dataset.py        # Dataset classes
│   ├── preprocess.py     # Text preprocessing
│   ├── train.py          # Training utilities
│   ├── inference.py      # Prediction interface
│   ├── eval.py           # Evaluation metrics
│   ├── ablation.py       # Ablation study runner
│   ├── attention_viz.py  # Attention visualization
│   └── utils.py          # Helper functions
├── de-san.ipynb          # Kaggle notebook
├── requirements.txt      # Dependencies
└── README.md
```

## Running on Kaggle

Use the provided `de-san.ipynb` notebook which is optimized for Kaggle's environment:

1. Upload the notebook to Kaggle
2. Enable GPU accelerator
3. Run all cells

The notebook includes:
- Model training demo
- Evaluation with bootstrap CIs
- Results table generation
- Attention visualization

## Citation

```bibtex
@article{desan2024,
  title={Dynamic Event-Aware Sentiment Adaptation Network (DE-SAN): 
         Bridging the Semantic Gap in Cryptocurrency Volatility Forecasting},
  author={...},
  journal={...},
  year={2024}
}
```

## License

MIT License
