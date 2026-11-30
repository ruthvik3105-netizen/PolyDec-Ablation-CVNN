"""Inference-only interventions on learned polynomial orders."""
from collections.abc import Callable, Iterable
from contextlib import contextmanager

import torch
from src.projection import PolyDec


@contextmanager
def mask_orders(model: torch.nn.Module, orders: Iterable[int]):
    """Temporarily zero selected orders in every PolyDec; restore on exit.

    Do not train or run concurrent inference while weights are masked.
    """
    orders = set(orders)
    saved = []
    try:
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, PolyDec):
                    weight = module.projection.weight
                    saved.append((weight, weight.detach().clone()))
                    indices = [k for k, (i, j) in enumerate(module.powers)
                               if i+j in orders]
                    weight[:, indices] = 0
        yield
    finally:
        with torch.no_grad():
            for weight, original in saved:
                weight.copy_(original)


def evaluate_order_importance(model: torch.nn.Module,
                              evaluate_mse: Callable[[torch.nn.Module], float],
                              include_truncation: bool = True) -> list[dict]:
    """Evaluate intact and masked models without retraining.

    evaluate_mse(model) must return mean complex reconstruction MSE on the
    SAME clean, fixed held-out examples on each call. All PolyDec modules are
    masked jointly. Original weights and train/eval flags are restored.
    """
    orders = sorted({i+j for module in model.modules() if isinstance(module, PolyDec)
                     for i, j in module.powers})
    if not orders:
        return []  # Norm baseline has no polynomial orders.
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            baseline = float(evaluate_mse(model))
            rows = [dict(intervention='intact', removed_orders='', mse=baseline,
                         delta_mse=0.)]
            interventions = [('remove_order', [m]) for m in orders]
            if include_truncation:
                # Retain low-order terms only; avoid duplicate single-order cases.
                interventions += [('truncate', orders[k:]) for k in range(1, len(orders)-1)]
            for kind, removed in interventions:
                with mask_orders(model, removed):
                    mse = float(evaluate_mse(model))
                rows.append(dict(intervention=kind,
                                 removed_orders=','.join(map(str, removed)),
                                 mse=mse, delta_mse=mse-baseline))
        return rows
    finally:
        for module, training in modes:
            module.training = training
