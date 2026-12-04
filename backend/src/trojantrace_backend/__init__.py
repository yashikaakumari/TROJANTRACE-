"""TrojanTrace X control plane.

This package must never import torch, transformers or any code that loads
model weights. ``tests/unit/backend/test_no_ml_imports.py`` enforces it.
"""
