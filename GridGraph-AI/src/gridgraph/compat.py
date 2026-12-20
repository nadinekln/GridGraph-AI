"""Compatibility shims. Import this module BEFORE torch_geometric.

Some recent PyTorch builds no longer expose ``torch.jit.script`` which
PyTorch Geometric calls at import time. The shim only installs no-op
fallbacks when the attributes are missing; it never overrides real ones.
"""
import warnings
warnings.filterwarnings("ignore", message=".*Numba.*")
import torch

if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda obj=None, *a, **k: obj  # type: ignore[attr-defined]
for _n in ("unused", "ignore"):
    if not hasattr(torch.jit, _n):
        setattr(torch.jit, _n, lambda f=None, *a, **k: f)
