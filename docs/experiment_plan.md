# Final Verified Real-PolSAR Benchmark (RADARSAT-2 San Francisco T3, 51 Runs)
All final results reported in presentation/AI31203_Revised_Project_Presentation.pdf are stored under results/polsar_sf/polsar_sf_60ep/. Raw PolSAR binaries (data/) and trained checkpoints (checkpoints/) are excluded from git.
- Dataset: Real RADARSAT-2 San Francisco C-band full-pol coherency matrix T3 (1800x1380, 100% valid PSD pixels), compressed via train-calibrated, numerically invertible phase-preserving log-magnitude mapping (rel_err = 1.22e-7, 100.00% Cloude-Pottier H-alpha round-trip).
- Splits: 140 non-overlapping 128x128 macro-tiles assigned in a spatially balanced 70/15/15 grid -> 1,568 train / 352 val / 320 test 32x32 6-channel complex patches (mean H in [0.556, 0.589]). Leak-free means zero patch overlap and train-only normalization, not complete geographical independence.
- Architecture & Optimization: 2-stage symmetric autoencoder (6 -> 16 -> 32 -> 16 -> 6, ~47.6k params), ModReLU activation, AdamW (lr=2e-3, wd=1e-4), CosineAnnealingLR (60 epochs, batch 64), exponential Gumbel annealing (tau: 1.0 -> 0.2), matched per-seed Norm initialization across paired LPS variants. Best validation-MSE checkpoint selected per run for test evaluation.
- Matrix: 17 variants x 3 seeds (42, 43, 44) = 51 runs, 0 failures on NVIDIA RTX 3050 6GB (107/107 passing pytest unit tests).
- Proposed Improvement (ChebyPolyDec): Probed raw PolyDec (D2-D6) and observed a 7-order Stage-2 growth (0.089 -> 1.90e6) alongside non-monotonic MSE degradation. Evaluated ChebyPolyDec (smooth radial tanh compression + bounded tensor-product Chebyshev basis on [-1, 1]^2, 0 extra params relative to same-degree raw PolyDec, unconstrained linear weights): achieved 12/12 paired wins (D2: -5.83%, D3: -13.67%, D4: -9.55%, D6: -4.23%), beat Norm by -2.49% (3/3), and matched D1/MLP closely (-0.34% vs MLP, 2/3, not established as statistically significant). Max observed LPS numerical shift error across 42 runs / 80,640 checks was <= 0.0046% (rounded 0.00%).
- Key Limitations: ChebyPolyDec couples radial tanh compression with a Chebyshev basis (no normalized-monomial control experiment); 3 seeds and 1 geographical SAR scene; circular shift equivariance only under unique maximum phase scores; synthetic complex AWGN is not a complete physical model of SAR speckle.

(The original preliminary synthetic development logs remain archived below for full git traceability.)*

---

# Experiments - Member 3

## Commands (run from the repository root)

```bash
pip install -r requirements.txt
python -m pytest -q
python train.py --stand_in --epochs 1 --tag smoke
python evaluate.py --stand_in --tag smoke --validation_only
python evaluate.py --stand_in --tag smoke
python train.py --epochs 1 --variants norm d2 --tag member1-pilot
python evaluate.py --tag member1-pilot
```

The stand-in is for pipeline development and diagnostics only. Its checkpoints
and outputs are isolated under `checkpoints/stand_in/` and `results/stand_in/`;
all stand-in CSV rows also identify `model_source=stand_in`. Never report these
as final architecture results. A checkpoint's source must match the evaluation
flag; the evaluator refuses to silently cross that boundary.

Outputs include validation and test metrics, training curves, status,
coefficients, order contributions, order-removal results, corruption scores,
and plots under `results/<tag>/`. Stand-in evaluations additionally report
selection-mode MSE, phase frequencies, and pairwise phase disagreements.
Checkpoints retain best-validation weights and the full training history.
Completed variants survive interruptions; the active variant restarts from
epoch 1. Use a new tag when changing settings; `--overwrite` is for matching settings.

## Protocol

| Item | Setting |
|---|---|
| Data | Synthetic complex64, 1 x 32 x 32; Gaussian-envelope complex sinusoids, unit mean power |
| Splits | 256 / 64 / 64, fixed data seeds 0 / 1 / 2 |
| Optional real data | `--data file.npy`, complex (H,W) or (C,H,W); spatial 70% / 15% / 15% columns |
| Variants | Norm, PolyDec degrees 1-4 |
| Optimizer | Adam, 1e-3, batch 16, hidden channels 4-8 |
| Initial epoch budget | 5; choose a longer budget using validation curves only |
| Model selection | Lowest validation MSE; test split is for final reporting only |
| Fairness | Per seed: copied common initial weights, same sample order and seed |

The synthetic data is a structured methodological test, not PolSAR data or a
PolSAR replication. The optional single-image split has no pixel overlap, but
nearby columns can remain spatially correlated. Record the data source and the
split method when reporting results.

## One-factor diagnostics

These were run during development, before Member 1's model was integrated. Keep all other
settings fixed, use seeds 42, 43, and 44, and inspect only validation metrics
when choosing configuration values. Hidden size 2 is outside the README's
4-8 range and is diagnostic only.

```bash
python train.py --stand_in --hidden 2 --epochs 5 --seeds 42 43 44 --tag diag-hidden-2
python train.py --stand_in --hidden 4 --epochs 5 --seeds 42 43 44 --tag diag-hidden-4
python train.py --stand_in --hidden 8 --epochs 5 --seeds 42 43 44 --tag diag-hidden-8
python evaluate.py --stand_in --tag diag-hidden-2 --validation_only
python evaluate.py --stand_in --tag diag-hidden-4 --validation_only
python evaluate.py --stand_in --tag diag-hidden-8 --validation_only

python train.py --stand_in --hidden 4 --epochs 1 --seeds 42 43 44 --tag diag-epochs-1
python train.py --stand_in --hidden 4 --epochs 10 --seeds 42 43 44 --tag diag-epochs-10
python evaluate.py --stand_in --tag diag-epochs-1 --validation_only
python evaluate.py --stand_in --tag diag-epochs-10 --validation_only
```

The hidden-4, five-epoch run also supplies the middle point for the epoch
comparison. Diagnostic evaluation records per-epoch PolyDec gradient norms,
validation MSE for learned/random/fixed phase selection, each phase's selection
frequency, and pairwise variant disagreement on the same validation examples.
Random selection is seeded identically across variants. Fixed selection always
uses phase 0. These selection comparisons are stand-in diagnostics, not
replacements for Member 1's architecture tests. Selection diagnostics are only
implemented for the stand-in.

After deciding the epoch budget and hidden size from validation, train the
final Norm and degree 1-4 variants with at least three seeds. Only then run
`python evaluate.py` to use the held-out test split for final metrics, shared
seeded noise corruption at clean/30/20/10/0 dB, and Member 2's order analysis.
No hyperparameter or model-selection decisions may use those test results.

## Final experiment (Member 1 model)

```bash
python train.py --hidden 8 --epochs 100 --seeds 42 43 44 --tag main100
python evaluate.py --tag main100 --validation_only
python evaluate.py --tag main100
```

Synthetic data (256 / 64 / 64), CPU, batch 16, Adam 1e-3, 15 runs, 0 failed.
The epoch budget was raised from 5 to 30 and then 100 using training and
validation curves, and fixed at 100 before test evaluation.

| Model | Validation MSE | Test MSE | Test minus Norm (paired mean +/- std) | Parameters | Seconds per epoch |
|---|---:|---:|---:|---:|---:|
| Norm | 0.006121 | 0.005571 | - | 2068 | 0.306 |
| PolyDec 1 | 0.006143 | 0.005587 | +0.000016 +/- 0.000040 | 2071 | 0.318 |
| PolyDec 2 | 0.006166 | 0.005663 | +0.000092 +/- 0.000075 | 2074 | 0.317 |
| PolyDec 3 | 0.006707 | 0.006083 | +0.000512 +/- 0.000151 | 2078 | 0.326 |
| PolyDec 4 | 0.006805 | 0.006125 | +0.000554 +/- 0.000453 | 2083 | 0.331 |

Full-precision values are in `results/main100/`.

- Higher polynomial degree did not improve reconstruction. Norm and degree 1 were
  practically tied, degree 2 was slightly higher in all three seeds, and degrees
  3 and 4 were about 9-10% higher in all three seeds.
- Measured circular shift error was 0.0 in all 15 runs.
- Training loss and validation MSE were still falling at epoch 100, so these are
  fixed-budget results. Slower learning and a worse final solution cannot be separated.
- Epoch times include gradient logging, which does extra work for PolyDec.
  Treat timing differences as indicative.
- Three seeds and synthetic data only. This is not evidence about PolSAR data.

### Noise robustness (test MSE against clean targets, mean of 3 seeds)

| Input SNR | Norm | d1 | d2 | d3 | d4 |
|---|---:|---:|---:|---:|---:|
| clean | 0.005571 | 0.005587 | 0.005663 | 0.006083 | 0.006125 |
| 30 dB | 0.006219 | 0.006225 | 0.006325 | 0.006765 | 0.006801 |
| 20 dB | 0.012116 | 0.012139 | 0.012169 | 0.012614 | 0.012639 |
| 10 dB | 0.068729 | 0.068643 | 0.068763 | 0.069155 | 0.068817 |
| 0 dB | 0.586949 | 0.586268 | 0.587077 | 0.583920 | 0.581086 |

Error rises steeply with noise for every variant. Degrees 3 and 4 remain worse
than Norm in all seeds at 30 and 20 dB. At 10 dB the differences are mixed. At
0 dB, degrees 1, 3 and 4 are lower than Norm in all three seeds, by at most about
1% on average. No variant is consistently more robust across noise levels.

### Polynomial order analysis (clean test split, no retraining)

Removing orders changed test MSE very little: at most about 2e-4 in any single
run, with both signs, and in many runs not at all. No order was consistently
important across seeds. Higher-order terms often had the largest contribution
magnitudes, but magnitude did not translate into a consistent MSE effect.

## Metrics and interpretation

- Complex MSE is the mean of `abs(reconstruction-target)**2`.
- Shift error compares `f(roll(x))` with `roll(f(x))` in eval mode and includes odd shifts.
- One complex trainable scalar counts as two real parameters.
- Epoch time measures training only; evaluation excludes epoch one when possible.
- Noise variance is `P/(2*10**(SNR/10))` per real component, and noisy inputs are scored against clean targets.
- PolyDec order contribution uses captured inference logits; order-removal MSE is an inference-only intervention.
- A tiny MSE difference relative to its between-seed spread is not evidence that a variant is better.
- Higher polynomial degree is not guaranteed to improve accuracy, convergence, or robustness.

## Verified development diagnostics (stand-in only)

These are actual CPU runs on the synthetic data, with seeds 42/43/44. They
verify the pipeline and diagnose this stand-in/task pair; they are **not final
Member 1 results and must not be presented as the project conclusion**.

| Validation comparison | Norm mean MSE |
|---|---:|
| Hidden 2, 5 epochs (diagnostic only; below README range) | 0.66320 |
| Hidden 4, 5 epochs | 0.20784 |
| Hidden 8, 5 epochs | 0.05602 |
| Hidden 4, 1 epoch | 0.83586 |
| Hidden 4, 10 epochs | 0.08671 |
| Hidden 8, 10 epochs | 0.02371 |

Validation error continued falling through epoch 10. For hidden 8 and 10
epochs, each PolyDec degree's paired MSE difference from Norm was between
0.00010 and 0.00013. The mean PolyDec gradient norms were nonzero (about
5.7e-5 to 6.4e-5); this rules out gradients being exactly absent in the
stand-in, but does not prove that the learned coefficients are useful.

On the validation split, learned,random and fixed-phase MSEs were very close;
the learned rule was not consistently better. Nonetheless, learned phase
choices differed from Norm on about 38-42% of validation images, and
degree-to-degree disagreement was about 7-14%. This points to a reconstruction
task that is insensitive to the selection differences, rather than identical
phase decisions. Removing polynomial orders changed test MSE by small,
seed-dependent amounts with both signs.

After freezing hidden 8 and 10 epochs using validation only, the stand-in test
MSEs were 0.02101 (Norm), 0.02104 (degree 1), 0.02098 (degree 2), 0.02102
(degree 3), and 0.02106 (degree 4), each averaged over three seeds. Stand-in
shift error was 0.0 for every variant. Across variants, mean test MSE rose
from 0.0210 clean to 0.0215/0.0260/0.0711/0.5179 at 30/20/10/0 dB. These
numbers describe only the stand-in on these synthetic examples.

## Paper context

The attached paper copy lacks appendices. The authors' public arXiv version
(arXiv:2511.21250) includes Appendix F.3: its PolSAR autoencoder used 50
epochs, 64 initial channels, two encoder/decoder layers, AdamW at 5e-4, and an
annealed Gumbel temperature. Those values describe a different, much larger
experiment and do not replace this README's reduced synthetic configuration.
