# Final Benchmark Extension: Bounded `ChebyPolyDec` (`src/projection.py`)

In the two-stage RADARSAT-2 San Francisco PolSAR benchmark, unnormalized `PolyDec` (`D2–D6`) exhibited non-monotonic reconstruction degradation alongside 7-order Stage-2 growth in phase-centered contributions (`D6`: `0.089 → 1.90×10⁶`).

- **Formulation (`ChebyPolyDec`):**
  1. Smooth radial compression: `r = sqrt(Re(z)^2 + Im(z)^2 + 1e-12)`, `z_tilde = (tanh(r) / r) * z = a_tilde + j * b_tilde`, preserving phase for nonzero inputs while mapping `(a_tilde, b_tilde)` into `(-1, 1)^2`.
  2. Tensor-product Chebyshev polynomial basis: `T_i(a_tilde) * T_{m-i}(b_tilde) ∈ [-1, 1]` for `1 <= m <= M` (orthogonal on `[-1, 1]^2` under the Chebyshev product weight, not on the unit disk or empirical SAR distribution). Learned linear weights remain unconstrained.
- **Parameter Counts (Identical to Same-Degree Raw `PolyDec`, Not `Norm`):**
  - 1 stage: `D2: 6`, `D3: 10`, `D4: 15`, `D6: 28`
  - 2 stages: `D2: +12`, `D3: +20`, `D4: +30`, `D6: +56` (`0` additional parameters relative to same-degree raw `PolyDec`).
- **Empirical Results (12/12 Paired Wins Over Raw `PolyDec`):**
  - `D2`: `−5.83%` MSE (`0.0570`, Phase MAE `28.10°`, `H-alpha` F1 `53.63%`, `3/3` wins)
  - `D3`: `−13.67%` MSE (`0.05697`, `3/3` wins; `−2.49%` vs. `Norm`, `3/3`; `−0.34%` vs. `MLP`, `2/3` — marginal / not statistically significant)
  - `D4`: `−9.55%` MSE (`0.0571`, `3/3` wins)
  - `D6`: `−4.23%` MSE (`0.0570 ± 0.0018`, `3/3` wins; Stage-2 peak contribution reduced from `1.90×10⁶` to `0.186`)
- **Key Limitation:** `ChebyPolyDec` simultaneously introduces radial `tanh` compression and a tensor-product Chebyshev basis; without a normalized-monomial control experiment, the individual contributions of these two changes cannot be isolated.

*(Original Member 2 PolyDec notes preserved below.)*

---

# PolyDec: implementation and experiment handover (Member 2)

## Projection

Based on Eq. 13 in Gabot et al., *Shift-Equivariant Complex-Valued Convolutional Neural Networks*, WACV 2026. For z = a + jb,

`g_M(z) = beta + sum_{m=1}^M sum_{i=0}^m theta[m,i] * a**i * b**(m-i)`.

`src/projection.py` defines `build_projection("norm")` (magnitude, no trainable parameters) and `build_projection("polydec", degree=M)`. Both map complex logits of shape `(B, 4)` to real logits of the same shape. One scalar map is shared by all phase candidates, so permuting candidates permutes scores identically. This preserves the permutation property needed for LPS; it is not by itself a proof of full-model spatial equivariance. Use differentiable straight-through Gumbel Softmax and weighted candidate selection during training, hard argmax during evaluation; the full model must handle circular boundaries, consistent upsampling and score ties.

The nominal number of projection parameters (including bias) is `(M+1)*(M+2)/2`: degrees 1–6 have 3, 6, 10, 15, 21, 28. Shared bias cancels in softmax and argmax. Higher degrees can express more complex phase-selection rules but may be poorly conditioned on large logits; inspect finite values. Do not silently clamp or normalize just one variant. Norm is LPS Norm, not APS.

## Run tests

From the repository root, after installing requirements:

```bash
python -m pytest -q tests/test_projection.py tests/test_analysis.py
```

Tests cover degrees 1–6, exact quadratic calculations, parameter counts, permutation behavior, gradient flow through straight-through Gumbel Softmax, input validation, Norm, logit capture, contribution calculations, and order masking/restoration. These are isolated tests, not evidence of full-model reconstruction or shift equivariance.

## Member 3: integration into evaluation

Use the trained model with the fixed clean test loader. Each batch should be a complex tensor (adapt the batch unpacking if your dataset returns a tuple). The following example assumes the model returns the reconstructed tensor and all images share a shape. Aggregate squared error by number of complex elements, not by number of batches. Run on the same held-out split for every variant. Load the selected checkpoint before invoking this code. No optimizer or retraining is needed.

```python
import csv
from pathlib import Path
import torch
from src.projection import PolyDec
from analysis.coefficient_analysis import (
    coefficient_rows, order_contributions, capture_polydec_logits,
)
from analysis.order_importance import evaluate_order_importance

@torch.no_grad()
def evaluate_mse(model):
    total, count = 0.0, 0
    for x in test_loader:  # adapt if loader yields tuple/dict
        x = x.to(device)
        y = model(x)
        total += (y - x).abs().square().sum().item()
        count += x.numel()
    return total / count

# Set variant to e.g. 'polydec_d4' or 'norm'. Include seed in filenames
# if running multiple seeds. Model and loader must already exist.
model.eval()
with capture_polydec_logits(model) as captured:
    clean_mse = evaluate_mse(model)

coef, contrib = [], []
for name, module in model.named_modules():
    if isinstance(module, PolyDec) and captured[name]:
        logits = torch.cat(captured[name], dim=0)
        coef.extend(dict(variant=variant, module=name, **row)
                    for row in coefficient_rows(module))
        contrib.extend(dict(variant=variant, module=name, **row)
                       for row in order_contributions(module, logits))

# Release captured logits before repeating inference.
del captured
importance = [dict(variant=variant, **row)
              for row in evaluate_order_importance(model, evaluate_mse)]

Path('results').mkdir(exist_ok=True)
for kind, rows in [('coefficients', coef), ('order_contributions', contrib),
                   ('order_importance', importance)]:
    if rows:
        with open(f'results/{variant}_{kind}.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
```

The capture hook automatically finds every PolyDec module, including a standalone module, and removes its hooks on exit. Use a limited held-out subset for logit capture if memory is an issue. The Norm baseline returns no polynomial rows. Use a fixed test dataset with no stochastic augmentation, deterministic hard selection, and no training during these interventions. `evaluate_order_importance` temporarily masks the selected orders jointly across all PolyDec modules and restores original weights and train/eval flags even on errors. It reports intact, individual-order removal, and optional truncation interventions. The caller must provide a deterministic scalar MSE callback. If time is tight, pass `include_truncation=False` or run importance only on the highest successfully trained degree and explicitly report that restriction.

## Interpretation

- Raw coefficients are descriptive, not directly comparable across different feature scales.
- Mean absolute contribution measures the magnitude of the sum of terms within each order on observed logits. Phase-centered mean absolute contribution removes offsets common to all candidates, since those offsets cannot affect selection. Neither measure establishes causal importance or additive percentages.
- Positive `delta_mse` after masking means removal worsened reconstruction on this test set; negative means it improved reconstruction. Order interactions and distribution shifts mean these deltas are not additive or definitive measures of intrinsic importance. Joint removal across modules is a model-level intervention.
- Compare reconstruction MSE, noise robustness, parameter counts and runtime across variants. Degree 1–4 plus Norm are the priority; extend to 5–6 if feasible. No guaranteed monotonic accuracy or noise sensitivity trend. If using a single seed, describe findings as exploratory. A synthetic dataset is a reduced-scale methodological test, not a replication of the PolSAR result.
- Shared pointwise projections preserve candidate permutation behavior, but the complete model's circular equivariance still needs an independent numerical test.

No trained-model results are included here. The utilities implement proposed analyses; whether they are novel relative to supplementary material remains unverified.
