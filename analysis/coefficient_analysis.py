"""Inspect learned PolyDec coefficients and their contributions to phase scores."""
from collections import defaultdict
from contextlib import contextmanager

import torch
from src.projection import PolyDec


def coefficient_rows(projection: PolyDec) -> list[dict]:
    """One CSV-ready row per monomial (bias deliberately omitted)."""
    weights = projection.projection.weight.detach().flatten().cpu().tolist()
    return [dict(order=i+j, real_power=i, imag_power=j, coefficient=w)
            for (i, j), w in zip(projection.powers, weights)]


@torch.no_grad()
def order_contributions(projection: PolyDec, logits: torch.Tensor) -> list[dict]:
    """Actual per-order contributions on complex logits (..., P).

    phase_centered_abs removes common offsets across candidate phases, which
    cannot affect argmax or softmax. Neither statistic proves causal importance.
    """
    if not torch.is_complex(logits) or logits.ndim < 1 or logits.numel() == 0:
        raise ValueError('Expected nonempty complex logits (..., P)')
    weight = projection.projection.weight.detach().flatten()
    z = logits.detach().to(weight.device)
    a, b = z.real, z.imag
    totals = defaultdict(list)
    for k, (i, j) in enumerate(projection.powers):
        totals[i+j].append(weight[k] * ((a**i)*(b**j)).to(weight.dtype))
    rows = []
    for order, terms in sorted(totals.items()):
        value = torch.stack(terms).sum(dim=0)
        centered = value - value.mean(dim=-1, keepdim=True)
        rows.append(dict(order=order, mean_abs_contribution=value.abs().mean().item(),
                         phase_centered_abs=centered.abs().mean().item()))
    return rows


@contextmanager
def capture_polydec_logits(model: torch.nn.Module):
    """Capture pre-projection logits, by module name, during a forward pass.

    Use only on a limited held-out evaluation subset. Hooks are always removed.
    Returned lists contain CPU tensors; concatenate batches along dimension 0.
    """
    captured = {}
    handles = []
    try:
        for name, module in model.named_modules():
            if isinstance(module, PolyDec):
                captured[name] = []
                def hook(_module, args, key=name):
                    captured[key].append(args[0].detach().cpu().clone())
                handles.append(module.register_forward_pre_hook(hook))
        yield captured
    finally:
        for handle in handles:
            handle.remove()
