from __future__ import annotations

from typing import Dict, Iterable, List, Tuple
import logging

import torch
from torch import Tensor, nn


def _get_module(model: nn.Module, layer_name: str) -> nn.Module | None:
    current: nn.Module = model
    for attr in layer_name.split("."):
        if not hasattr(current, attr):
            return None
        current = getattr(current, attr)
    return current


def register_activation_hooks(
    model: nn.Module, layer_names: Iterable[str], detach: bool = True
) -> Tuple[Dict[str, Tensor], List[torch.utils.hooks.RemovableHandle]]:
    """Register forward hooks to capture activations.

    ``detach=False`` keeps the activation in the autograd graph, so a loss built on it
    back-propagates to the input (adaptive attacks against a probe, JOURNAL_V3 P8).
    The default detaches, as every collection pipeline expects."""
    activations: Dict[str, Tensor] = {}
    handles: List[torch.utils.hooks.RemovableHandle] = []

    for name in layer_names:
        layer = _get_module(model, name)
        if layer is None and hasattr(model, "model"):
            layer = _get_module(getattr(model, "model"), name)
        if layer is None:
            logging.warning("Layer %s not found; skipping hook registration.", name)
            continue

        def _hook(module: nn.Module, _inp, output, *, layer_name: str = name):
            activations[layer_name] = output.detach() if detach else output

        handle = layer.register_forward_hook(_hook)
        handles.append(handle)
    return activations, handles
