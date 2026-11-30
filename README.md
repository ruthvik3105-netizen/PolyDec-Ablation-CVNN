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


## References

Original paper: Shift-Equivariant Complex-Valued Convolutional Neural Networks, WACV 2026.

Official repository:
https://github.com/QuentinGABOT/Equivariant_CVNN

Reference reconstruction implementation:
https://github.com/QuentinGABOT/Complex-valued-AEs-for-PolSAR-reconstruction
