"""Transformer model, shared trainer, and the tuning/benchmark/campaign launchers.

`from transformer.model import TransformerLM` keeps working: the package re-exports the
classes defined in model.py. The trainer runs as `python -m transformer.model.train`.
"""

from .model import MODEL_SIZES, TransformerConfig, TransformerLM

__all__ = ["MODEL_SIZES", "TransformerConfig", "TransformerLM"]
