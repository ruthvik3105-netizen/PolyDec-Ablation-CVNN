# Final Two-Stage Real PolSAR Architecture (`src/polsar_models.py`)

For the primary RADARSAT-2 San Francisco PolSAR benchmark (`results/polsar_sf/polsar_sf_60ep/`), the single-stage synthetic autoencoder (`src/model.py`, retained for test compatibility) was extended to a **two-stage symmetric complex autoencoder** (`EquivariantComplexAE`, ~47.6k real parameters):

- **Dataflow (`32×32 → 16×16 → 8×8 → 16×16 → 32×32`):**
  `Input (6, 32, 32)` → `Enc1 (6→16, Circ. 3×3 + modReLU)` → `Down1 (2×2 polyphase)` → `Enc2 (16→32, Circ. 3×3 + modReLU)` → `Down2 (2×2 polyphase)` → `Bottleneck (32→32, Circ. 3×3 + modReLU)` → `Up2 (matched IPoly w2) + Dec2 (32→16)` → `Up1 (matched IPoly w1) + Dec1 (16→6)`.
- **Complex Activation & Baselines:** Uses `ModReLU` (smoothed magnitude `r = sqrt(a^2 + b^2 + 1e-12)`, `init_bias = 0.0`, preserving phase wherever output is nonzero), benchmarked across **17 controlled variants × 3 seeds = 51 runs**: non-equivariant `Strided` & `LPF` (`FixedGridComplexAE`), parameter-matched `Dual-RVNN (LPS)` (`50,083` params), `APS`, `LPS Norm`, `Raw PolyDec D1–D6`, `LPS MLP`, `D2 (Split-ReLU)`, `D2 (+Post-LPF)`, and `ChebyPolyDec D2/D3/D4/D6`.
- **Equivariance & Training:** Theoretical circular shift equivariance holds when phase selection is unique (or paired with equivariant tie-breaking), matched down/upsampling weights are reused, and intermediate ops are shift-equivariant. Trained for 60 epochs (`AdamW`, `lr=2e-3`, `CosineAnnealingLR`, modified exponential Gumbel schedule `τ: 1.0 → 0.2`, best validation-MSE checkpoint selected). Numerically, all 42 evaluated LPS runs achieved maximum observed circular shift error `≤ 0.0046%` across 80,640 evaluations.

*(Original Member 1 single-stage architecture notes preserved below.)*

---

# Lightweight complex autoencoder and polyphase sampling

Independent reduced-scale implementation based on Gabot et al., *Shift-Equivariant Complex-Valued Convolutional Neural Networks*, WACV 2026, Sections 3.2–3.3 and Figure 1. This is not the authors' exact reconstruction architecture. No external code is copied.

## Model

For complex input `(B, 1, 32, 32)` with default hidden width 8:

| Stage | Output shape |
|---|---|
| Circular stride-one complex convolution + split ReLU | (B, 8, 32, 32) |
| Polyphase decomposition | (B, 4, 8, 16, 16) |
| Shared circular complex CNN + global mean pooling | (B, 4) complex logits |
| Norm or PolyDec + straight-through Gumbel Softmax / argmax | (B, 4) real selection weights |
| Weighted phase selection | (B, 8, 16, 16) |
| Circular stride-one complex bottleneck + split ReLU | (B, 8, 16, 16) |
| Matched polyphase zero-insertion | (B, 8, 32, 32) |
| Circular stride-one complex output convolution | (B, 1, 32, 32) |

Complex convolution uses the equivalent packed real block kernel `[[Wr, -Wi], [Wi, Wr]]`, yielding `Yr = Wr*Xr - Wi*Xi` and `Yi = Wi*Xr + Wr*Xi`, plus complex bias. Split ReLU is pointwise and does not break spatial shift equivariance. There is one sampling stage, no skip connection, no normalization, and no output activation. Scorer uses a 3x3 complex convolution, split ReLU, 1x1 complex convolution and spatial global mean pooling. The same scorer is applied to all four candidate phases. These design choices are for CPU feasibility, not claimed to match the paper's Appendix F.

## Sampling

The four candidates are x[..., r::2, c::2] for parity pairs (0,0), (0,1), (1,0), (1,1). Spatial shifts permute the candidates and circularly roll their coarse grids. Shared circular stride-one processing followed by global pooling is invariant to those coarse rolls. Shared real projection preserves the phase permutation. In eval mode, a unique maximum selects the corresponding phase after a shift. Matched upsampling uses the same selection weights and inserts the bottleneck values at that parity, with zeros elsewhere. The remaining layers commute with circular shifts. Thus full-model circular equivariance holds in exact arithmetic with unique winning scores.

Training uses straight-through hard Gumbel Softmax with temperature 1 by default. Both downsampling and upsampling retain differentiable selection weights instead of converting them to integer indices. Inference uses deterministic argmax. Independent Gumbel draws do not guarantee samplewise equivariance during training. Fixed-index argmax tie breaking can break equivariance for tied or nearly tied logits, and finite precision can change phase ordering. Even dimensions are required for decomposition. Circular shift equivariance does not imply equivariance to zero-padded shifts or rotations. Test on varied held-out inputs including odd shifts; report actual errors, not an assumed zero. Structured periodic signals can induce near/exact score ties; include localized, mixed-frequency signals rather than only pure sinusoids, and do not discard tied examples from the test results.

## Integration

```python
import torch
from src.model import ComplexAutoencoder

model = ComplexAutoencoder(in_channels=1, hidden_channels=8,
                           projection='polydec', degree=4,
                           tau=1.0, scorer_channels=4)
x = torch.randn(16, 1, 32, 32, dtype=torch.complex64)
y = model(x)
loss = (y-x).abs().square().mean()
loss.backward()
model.eval()
```

For the baseline use `projection='norm'`. This is LPS Norm, not APS. Keep all other architecture settings fixed. The model returns only the complex reconstruction. `model.down.projection` is the projection object; the Member 2 capture utility discovers it automatically. Parameter counting should include both real and imaginary convolution parameters; polynomial degree changes the number of projection parameters only.

Run from the root:

```bash
python -m pytest -q tests/test_sampling.py tests/test_projection.py tests/test_analysis.py
```

Unit tests cover convolution arithmetic, phase order and zero insertion, scorer permutation, full-model circular equivariance on random inputs for Norm and degrees 1–6, differentiable training, deterministic inference and the known tie limitation. Full training results are not part of this module.
