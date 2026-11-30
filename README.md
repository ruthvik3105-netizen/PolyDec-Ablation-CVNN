# Polynomial Degree Ablation in Shift-Equivariant CVNNs

Signal Processing Foundations for AI and ML (AI31203) Course Project

## Overview

This project investigates the effect of polynomial degree in the PolyDec projection function introduced in the paper *Shift-Equivariant Complex-Valued Convolutional Neural Networks* (WACV 2026).

We aim to identify the trade-off between reconstruction quality, computational efficiency and projection expressiveness while preserving circular shift equivariance.

## Research Question

How does varying the polynomial degree of the learnable complex-to-real projection function affect the performance of a shift-equivariant complex-valued autoencoder?

## Proposed Methodology

- Reproduce a lightweight complex-valued autoencoder.
- Incorporate Learnable Polyphase Sampling (LPS).
- Implement a configurable PolyDec projection function.
- Train and compare polynomial degrees 1, 2, 3 and 4.
- Use Norm projection as a baseline.
- Maintain identical experimental configurations across model variants.

## Evaluation Metrics

- Complex-valued reconstruction MSE
- Circular shift equivariance error
- Number of trainable parameters
- Training time per epoch
- Convergence behaviour

## Team Responsibilities

| Member | Responsibility |
|---|---|
| Member 1 | Complex autoencoder and polyphase sampling |
| Member 2 | PolyDec implementation and polynomial-degree investigation |
| Member 3 | Dataset preparation, training and evaluation |

## Development Guidelines

### Member 1 — Architecture

**Branch:** `member1-architecture`

Responsible files:
- `src/model.py`
- `src/sampling.py`
- `tests/test_sampling.py`
- `docs/architecture.md`

### Member 2 — Projection and Ablation

**Branch:** `member2-polydec`

Responsible files:
- `src/projection.py`
- `tests/test_projection.py`
- `docs/polydec_notes.md`

### Member 3 — Training and Evaluation

**Branch:** `member3-experiments`

Responsible files:
- `src/dataset.py`
- `src/metrics.py`
- `tests/test_metrics.py`
- `docs/experiment_plan.md`
- `train.py`
- `evaluate.py`

### Common Directories

- `data/`: Local datasets (not committed).
- `results/`: Experimental metrics, CSV files and plots.
- `presentation/`: Presentation materials.
- `docs/`: Technical documentation.

### Agreed Module Interfaces

- Projection: complex logits `(B, 4)` → real logits `(B, 4)`.
- Autoencoder: complex input `(B, C, H, W)` → reconstructed complex image of the same shape.
- Dataset: returns complex-valued image tensors.
- Metrics: compares original and reconstructed images.

### Collaboration Rules

1. Work on your assigned branch.
2. Modify your assigned files.
3. Commit and push completed components frequently.
4. Inform the team before changing shared interfaces.
5. Merge independently tested modules into `main` as soon as possible.
6. Do not push datasets, checkpoints or virtual environments.

## References

Original paper: Shift-Equivariant Complex-Valued Convolutional Neural Networks, WACV 2026.

Official repository:
https://github.com/QuentinGABOT/Equivariant_CVNN

Reference reconstruction implementation:
https://github.com/QuentinGABOT/Complex-valued-AEs-for-PolSAR-reconstruction
