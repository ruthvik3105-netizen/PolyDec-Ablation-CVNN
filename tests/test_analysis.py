import pytest
import torch
from src.projection import PolyDec, NormProjection
from analysis.coefficient_analysis import coefficient_rows, order_contributions, capture_polydec_logits
from analysis.order_importance import mask_orders, evaluate_order_importance


def test_contributions_and_capture():
    p = PolyDec(2)
    with torch.no_grad():
        p.projection.weight.fill_(1.)
    z = torch.tensor([[2+3j, 0j]])
    with capture_polydec_logits(p) as captured:
        p(z)
    assert len(captured['']) == 1
    p(z)
    assert len(captured['']) == 1  # hook removed
    rows = order_contributions(p, captured[''][0])
    assert rows[0]['mean_abs_contribution'] == 2.5  # (5 + 0)/2
    assert rows[1]['mean_abs_contribution'] == 9.5  # (19 + 0)/2
    assert rows[0]['phase_centered_abs'] == 2.5
    assert len(coefficient_rows(p)) == 5


def test_mask_and_exception_restore():
    p = PolyDec(3)
    original = p.projection.weight.detach().clone()
    with pytest.raises(RuntimeError):
        with mask_orders(p, [2, 3]):
            assert torch.count_nonzero(p.projection.weight[:, 2:]) == 0
            torch.testing.assert_close(p.projection.weight[:, :2], original[:, :2])
            raise RuntimeError('simulated evaluation failure')
    torch.testing.assert_close(p.projection.weight, original)


def test_order_importance():
    p = PolyDec(4)
    p.train()
    z = torch.tensor([[1+1j, 2+1j]])
    with torch.no_grad():
        p.projection.weight.fill_(1.)
        target = p(z).clone()
    original = p.projection.weight.detach().clone()
    rows = evaluate_order_importance(p, lambda model: (model(z)-target).square().mean().item())
    assert len(rows) == 7  # intact, 4 single orders, 2 truncations
    assert rows[0]['mse'] == 0
    assert all(r['delta_mse'] > 0 for r in rows[1:])
    assert p.training
    torch.testing.assert_close(p.projection.weight, original)
    assert evaluate_order_importance(NormProjection(), lambda model: 0.) == []
