# Polynomial Projection Complexity and Robustness in Shift-Equivariant CVNNs

Signal Processing Foundations for AI and ML (AI31203) Course Project

## Overview

We implement a lightweight complex-valued autoencoder with Learnable Polyphase Sampling (LPS), based on *Shift-Equivariant Complex-Valued Convolutional Neural Networks* (WACV 2026). Our extension investigates polynomial expressiveness, noise robustness and the importance of learned polynomial orders in PolyDec. This is a reduced-scale methodological reproduction and extension, not a claim of reproducing the original PolSAR results or of verified research novelty.

## Research Questions

- How does polynomial degree affect reconstruction quality, convergence and computational cost?
- Does polynomial degree affect robustness to complex Gaussian input noise?
- Do trained projections actually rely on higher-order terms?
- Is circular shift equivariance preserved across degrees under deterministic inference?

## Proposed Methodology

### A. Degree ablation

Train Norm (magnitude baseline) and PolyDec degrees 1–4 as the minimum experiment. Extend to degrees 5–6 if runtime permits; degrees 8 and 10 are optional. Keep architecture, dataset splits, optimizer, batch size, epoch budget and seed fixed. Use the same machine for all timing comparisons.

### B. Noise robustness

Evaluate the same trained models at clean, 30, 20, 10 and 0 dB SNR, using complex Gaussian noise with equal real/imaginary variance. For signal power P and target SNR s in dB, use variance P/(2*10**(s/10)) per real component. Use identical seeded noise realizations across models and compare reconstructions to clean targets. No retraining required. Report this as robustness to corruption, not trained denoising performance.

### C. Polynomial order importance

For each trained PolyDec, group coefficients by total polynomial order. Measure mean absolute order contributions on actual inference logits, rather than relying solely on raw coefficient magnitudes. Temporarily zero higher-order coefficients and evaluate reconstruction MSE without retraining; restore original weights after each intervention. Report changes relative to the intact model. Norm is excluded from polynomial coefficient analysis.

## Experimental Configuration

Starting configuration (adjust after a pilot run, before the full sweep):

| Setting | Value |
|---|---|
| Input | Complex64, 1 x 32 x 32 |
| Hidden channels | 4–8, fixed across variants |
| Downsampling stages | 1 |
| Train / validation / test samples | 256 / 64 / 64 |
| Batch size | 16 |
| Epochs | 5 initially |
| Optimizer | Adam, learning rate 0.001 |
| Seed | 42; additional seeds if feasible |

Use real complex-valued data if available; otherwise use reproducible structured synthetic complex images (e.g. Gaussian envelopes and complex sinusoids). Keep splits disjoint and fixed. Record actual settings and dataset choice. Do not present synthetic experiments as PolSAR replication.

## Evaluation Metrics

- Complex reconstruction MSE: mean squared magnitude of reconstruction error.
- Circular shift equivariance error: compare model output on rolled input with rolled output on original input, in eval mode, using several shifts including odd offsets.
- Projection and total trainable parameter counts.
- Training time per epoch and convergence curves.
- Reconstruction MSE versus SNR.
- Mean absolute contribution per polynomial order and MSE change after order removal.

## Team Responsibilities and Handover

| Member | Responsibility |
|---|---|
| Member 1 | Architecture, sampling, architecture tests and documentation |
| Member 2 | PolyDec, projection tests, coefficient/order analysis utilities and documentation |
| Member 3 | Dataset, training pipeline, integration, ALL training and evaluation runs, execution of analysis utilities, final results and plots |

Members 1 and 2 do not need to train models or wait for final results. They must merge tested modules, document interfaces and provide usage examples before signing off. Member 3 owns the integrated pipeline and all experimental execution.

## Development Guidelines

### Member 1 — Architecture

**Branch:** `member1-architecture`

Responsible files:
- `src/model.py`
- `src/sampling.py`
- `tests/test_sampling.py`
- `docs/architecture.md`

Deliver configurable Norm/PolyDec autoencoder, circular padding, matched polyphase down/up sampling, differentiable straight-through selection during training and deterministic argmax in evaluation. Test shapes, backward pass and circular shift equivariance (subject to ties and numerical precision). Document constructor and usage. Test independently with dummy complex inputs.

### Member 2 — Projection and Ablation Utilities

**Branch:** `member2-polydec`

Responsible files:
- `src/projection.py`
- `tests/test_projection.py`
- `analysis/__init__.py`
- `analysis/coefficient_analysis.py`
- `analysis/order_importance.py`
- `docs/polydec_notes.md`

Deliver configurable Norm and PolyDec, numerical/gradient/permutation tests, coefficient contribution and order removal utilities. Utilities should accept model/projection objects and tensors or an evaluation callback, rather than depend on checkpoint paths or the training pipeline. Provide a runnable example using dummy logits and document how Member 3 can execute them. No full training runs required.

### Member 3 — Integration, Training and Evaluation

**Branch:** `member3-experiments`

Responsible files:
- `src/dataset.py`
- `src/metrics.py`
- `tests/test_metrics.py`
- `docs/experiment_plan.md`
- `train.py`
- `evaluate.py`
- `results/` (all final metrics and plots)

Develop pipeline using dummy tensors/models while other members work. Expose projection and degree as configuration options. After merging, run integration smoke tests and a pilot epoch. Then train ALL variants, save local checkpoints, evaluate clean/noisy inputs, run Member 2's analysis utilities, and generate final CSVs and plots. Save results incrementally so completed experiments survive interruptions. Record failures or unfinished runs explicitly. Member 3 is the sole training operator.

### Common Directories

- `data/`: Local datasets (not committed).
- `results/`: Experimental metrics, CSV files and plots.
- `presentation/`: Presentation materials.
- `docs/`: Technical documentation.
- `analysis/`: Polynomial analysis utilities (Member 2 creates this directory).

### Agreed Module Interfaces

- Projection: `from src.projection import build_projection`; `build_projection("polydec", degree=2)` or `build_projection("norm")`. Complex logits `(B, 4)` -> real logits `(B, 4)`; shared weights across components.
- Autoencoder: proposed constructor `ComplexAutoencoder(in_channels=1, hidden_channels=8, projection="polydec", degree=2)`; complex input `(B, C, H, W)` -> same-shaped complex reconstruction. Members 1 and 3 must confirm constructor before integration.
- Dataset: returns complex-valued image tensors; clean reconstruction target is the input itself.
- Metrics: compare original and reconstructed images.
- Analysis: Member 2 documents exact function signatures and how to capture inference logits and locate PolyDec modules; Member 3 integrates those calls.

### Collaboration Rules

1. Work on assigned branches and files; communicate interface changes immediately.
2. Merge tested modules into `main` as soon as possible. Member 3 may handle integration fixes after handover.
3. Members 1 and 2 must leave test commands, usage examples, known limitations and a handover message before signing off.
4. Member 3 pulls merged code, runs the integrated tests and owns all experimental execution.
5. Do not push datasets, checkpoints or virtual environments. Commit small result CSVs, plots and configuration details.
6. Do not fabricate missing results or claim unverified novelty. Cite reused code and the original paper; check licensing before copying external code.

## Tonight's Execution Priority

1. Merge architecture and projection modules and analysis utilities.
2. Run integrated smoke test and pilot epoch.
3. Train Norm and degrees 1–4 with identical settings; extend to 5–6 only if feasible.
4. Evaluate noise robustness and order importance using saved models.
5. Commit results and plots; complete presentation with measured findings and limitations.

Suggested result files: `results/clean_metrics.csv`, `results/noise_metrics.csv`, `results/order_importance.csv`, `results/training_curves.csv`, `results/plots/`.

## Presentation (15 minutes + 5 minutes Q&A)

- Member 1 (5 min): motivation, signal processing background, architecture and shift equivariance.
- Member 2 (5 min): PolyDec formulation, degree ablation, noise sensitivity hypothesis and order importance methodology.
- Member 3 (5 min): dataset, experimental protocol, measured results, limitations and conclusion.

Members 1 and 2 prepare their slides before signing off. Member 3 adds experimental plots and findings. Review the final deck together before the presentation. Keep hypotheses distinct from observed results.

## References

Original paper: Shift-Equivariant Complex-Valued Convolutional Neural Networks, WACV 2026.

Official repository:
https://github.com/QuentinGABOT/Equivariant_CVNN

Reference reconstruction implementation:
https://github.com/QuentinGABOT/Complex-valued-AEs-for-PolSAR-reconstruction
