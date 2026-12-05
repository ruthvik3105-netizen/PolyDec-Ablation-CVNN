# Shift-Equivariant Complex-Valued Autoencoders for Polarimetric SAR Reconstruction

**AI31203: Signal Processing Foundations for AI and ML — Revised Course Project**
*Department of Artificial Intelligence, Indian Institute of Technology Kharagpur*
*Team: M B Thejesshwar | Ruthvik Devarakonda | Saichandan*

Based on **Gabot et al., *Shift-Equivariant Complex-Valued Convolutional Neural Networks* (IEEE/CVF WACV 2026)**, this repository evaluates and extends complex-valued Learnable Polyphase Sampling (LPS) on real full-polarimetric **RADARSAT-2 San Francisco C-band SAR ($\mathbf{T}_3$)** imagery across **17 controlled variants × 3 seeds = 51 GPU runs** and **107 passing automated unit tests**.

> **Archived Preliminary Study vs. Primary Benchmark:** Earlier synthetic development results (`1×32×32` sinusoids, 1-stage model) remain archived under `results/main100/` for git traceability. All primary findings and the revised 18-slide presentation (`presentation/AI31203_Revised_Project_Presentation.pdf`) correspond to the real RADARSAT-2 San Francisco PolSAR benchmark under `results/polsar_sf/polsar_sf_60ep/`. Raw PolSAR binaries (`data/`) and trained model weights (`checkpoints/`) are excluded from git and must be downloaded/generated using the reproduction commands below.

---

## Key Contributions & Verified Empirical Findings

1. **Controlled 17-Variant Real PolSAR Benchmark (51 GPU Runs):**
   - Evaluated on **1,568 training, 352 validation, and 320 test** `32×32` 6-channel complex patches extracted from spatially disjoint `128×128` macro-tiles of the `1800×1380` RADARSAT-2 San Francisco $\mathbf{T}_3$ scene using train-calibrated, numerically invertible phase-preserving log compression (`rel_err = 1.22×10⁻⁷`, `100.00%` Cloude-Pottier $H-\alpha$ round-trip). *(Leak-free refers to non-overlapping patches and train-only normalization, not complete geographical independence.)*
   - `ChebyPolyDec D3` (`47,636` params) reduces test MSE by **−49.41%**, lowers off-diagonal complex Phase MAE by **−21.33°**, and improves Cloude-Pottier $H-\alpha$ Macro F1 by **+8.31 percentage points** (`53.42%` vs. `45.11%`; `ChebyPolyDec D2`: `+8.52` percentage points) relative to parameter-matched `Dual-RVNN (LPS)` (`50,083` params).
   - Under theoretical unique maximum phase scores (or equivariant tie-breaking), matched polyphase down/upsampling with shift-equivariant intermediate layers is circularly shift-equivariant. Numerically, all **42 evaluated learnable LPS runs** achieved **near-zero circular shift error (maximum observed ≤ 0.0046% across 80,640 shift evaluations; rounded to `0.00%` in tables)**, with no tie failures observed—contrasting with non-equivariant `Strided` (`11.63%` mean / `23.61%` mean-of-seed-max), `LPF` (`5.61%` / `10.47%`), and `APS` (one homogeneous ocean near-tie failure of `12.75%` in seed 42, giving a `4.25%` mean of per-seed maxima).

2. **Stage-2 Monomial Amplification Diagnosis & Proposed `ChebyPolyDec` Alternative (0 Additional Parameters vs. Same-Degree Raw `PolyDec`):**
   - Unnormalized raw `PolyDec` (`D2–D6`) exhibits non-monotonic degradation (`D2: +6.2%`, `D3: +15.7%`, `D4: +10.7%` vs. `D1`), alongside a **7-order Stage-2 growth** in phase-centered contributions for `D6` (`O1: 0.089 → O6: 1.90×10⁶`)—a plausible contributing mechanism to degraded higher-degree optimization.
   - We implement **`ChebyPolyDec`** (`src/projection.py`): smooth radial compression $r_l = \sqrt{a_l^2 + b_l^2 + \varepsilon},\; \tilde{z}_l = \frac{\tanh(r_l)}{r_l} z_l$ followed by a **bounded tensor-product Chebyshev polynomial basis** $T_i(\tilde{a}_l) T_{m-i}(\tilde{b}_l) \in [-1, 1]$ (orthogonal on $[-1, 1]^2$ under the Chebyshev product weight, matching raw `PolyDec`'s parameter count at the same degree; learned linear weights remain unconstrained).
   - **`ChebyPolyDec` achieves 12/12 paired wins** over same-degree raw `PolyDec` (`D2: −5.83%`, `D3: −13.67%`, `D4: −9.55%`, `D6: −4.23%` MSE), reduces Stage-2 `D6` peak contribution from `1.90×10⁶` to `0.186`, outperforms `LPS Norm` (`−2.49%` MSE, `3/3` paired wins), and achieves **comparable performance to `PolyDec D1` and `LPS MLP`** (`−0.34%` vs. `MLP`, `2/3` wins—marginal and not established as statistically significant).

3. **Signal-Processing Ablations & Controlled Noise Robustness:**
   - **Phase-Preserving Activation:** `modReLU` (preserves phase wherever output is nonzero) reduces MSE by **−37.87%** and Phase MAE by **−13.59°** vs. `Split-ReLU` (`3/3` paired wins).
   - **2D-FFT Spectral Evidence:** Post-upsampling LPF (`D2 +Post-LPF`) increases MSE by `+50.1%` vs. unblurred `D2` (`0.0909` vs. `0.0606`) and strongly attenuates high-frequency radar power (`D2 → D2 +Post-LPF`: `1.25 → 0.47`, Ground Truth: `2.02`), providing empirical support for Gabot et al. Sec. 4.4's omission of post-LPF in reconstruction.
   - **Controlled Complex AWGN (30, 20, 10, 0 dB):** From Clean to 20 dB, complex LPS models perform best among evaluated learnable equivariant models on both MSE and $H-\alpha$ OA (non-equivariant CVNN Strided achieves lower absolute MSE: 0.056 clean, 0.077 at 10 dB). At `10 dB`, `CVNN LPF` edges `Cheby D3` in $H-\alpha$ OA (`68.6%` vs. `67.9%`) while `Cheby D3` maintains lower MSE (`0.078` vs. `0.119`). At extreme **`0 dB`**, `Dual-RVNN` achieves the lowest MSE (`0.170`) while `CVNN LPF` achieves the best $H-\alpha$ OA (`60.2%`, vs. `Cheby D3` `0.263` / `51.9%`). Projection degree had limited influence on AWGN robustness in our experiments.

![ChebyPolyDec vs Raw PolyDec Comparison](results/polsar_sf/polsar_sf_60ep/plots/fig9_cheby_vs_polydec.png)

---

## Verified Benchmark Summary (320 Held-Out San Francisco Test Patches, 3-Seed Mean ± Std)

| Model Variant | Domain | Params (+Proj) | Test MSE (↓) | Recon. SNR (dB) | Phase MAE (°) | $H-\alpha$ OA / F1 (%) | Cr. S. Mean / Mean-of-Max (↓) |
|---|:---:|---:|---:|---:|---:|---:|---:|
| CVNN Strided | $\mathbb{C}$ | 40,620 (+0) | `0.0560 ± 0.0007` | 12.99 | 27.97° | 71.58 / 53.70 | 11.63% / 23.61% |
| CVNN LPF (BlurPool) | $\mathbb{C}$ | 40,620 (+0) | `0.1110 ± 0.0019` | 10.02 | 37.13° | 69.93 / 48.52 | 5.61% / 10.47% |
| Dual-RVNN (LPS) | $\mathbb{R}$ | 50,083 (+0) | `0.1126 ± 0.0011` | 9.96 | 49.44° | 66.47 / 45.11 | 0.00% / 0.00%† |
| CVNN APS | $\mathbb{C}$ | 40,620 (+0) | `0.0567 ± 0.0005` | 12.93 | 28.14° | 71.31 / 53.40 | 0.01% / 4.25%* |
| LPS Norm | $\mathbb{C}$ | 47,616 (+0) | `0.0584 ± 0.0017` | 12.80 | 28.53° | 71.16 / 53.11 | 0.00% / 0.00%† |
| LPS PolyDec D1 | $\mathbb{C}$ | 47,622 (+6) | `0.0570 ± 0.0014` | 12.91 | 28.16° | 71.36 / 53.46 | 0.00% / 0.00%† |
| LPS PolyDec D2 | $\mathbb{C}$ | 47,628 (+12) | `0.0606 ± 0.0013` | 12.65 | 29.25° | 70.96 / 52.81 | 0.00% / 0.00%† |
| LPS PolyDec D3 | $\mathbb{C}$ | 47,636 (+20) | `0.0660 ± 0.0030` | 12.28 | 30.89° | 70.47 / 51.96 | 0.00% / 0.00%† |
| LPS PolyDec D4 | $\mathbb{C}$ | 47,646 (+30) | `0.0631 ± 0.0040` | 12.47 | 30.13° | 70.85 / 52.40 | 0.00% / 0.00%† |
| LPS PolyDec D6 | $\mathbb{C}$ | 47,672 (+56) | `0.0595 ± 0.0017` | 12.72 | 29.07° | 71.28 / 53.22 | 0.00% / 0.00%† |
| LPS MLP | $\mathbb{C}$ | 47,746 (+130) | `0.0572 ± 0.0012` | 12.90 | 28.21° | 71.43 / 53.49 | 0.00% / 0.00%† |
| D2 (Split-ReLU) | $\mathbb{C}$ | 47,516 (+12) | `0.0975 ± 0.0027` | 10.58 | 42.84° | 68.66 / 48.35 | 0.00% / 0.00%† |
| D2 (+Post-LPF) | $\mathbb{C}$ | 47,628 (+12) | `0.0909 ± 0.0041` | 10.88 | 34.15° | 70.86 / 50.44 | 0.00% / 0.00%† |
| **ChebyPolyDec D2 (Ours)** | $\mathbb{C}$ | 47,628 (+12) | `0.0570 ± 0.0015` | 12.91 | **28.10°** | **71.40 / 53.63** | 0.00% / 0.00%† |
| **ChebyPolyDec D3 (Ours)** | $\mathbb{C}$ | 47,636 (+20) | **`0.0570 ± 0.0017`** | **12.91** | 28.12° | 71.39 / 53.42 | 0.00% / 0.00%† |
| **ChebyPolyDec D4 (Ours)** | $\mathbb{C}$ | 47,646 (+30) | `0.0571 ± 0.0019` | 12.91 | 28.15° | 71.42 / 53.32 | 0.00% / 0.00%† |
| **ChebyPolyDec D6 (Ours)** | $\mathbb{C}$ | 47,672 (+56) | `0.0570 ± 0.0018` | 12.91 | 28.13° | 71.39 / 53.62 | 0.00% / 0.00%† |

*†`0.00%` is rounded; the actual maximum observed finite-precision circular shift error across all 42 LPS runs (80,640 evaluations) was ≤ 0.0046%. \*`APS` had one homogeneous ocean near-tie failure of `12.75%` in seed 42 (yielding a `4.25%` mean of per-seed maxima). Note: `CVNN Strided` achieves the lowest clean unshifted MSE (`0.0560`) without equivariance; `APS` edges `Cheby D3` (`0.05697`) in clean MSE (`0.0567`), while `Cheby D3`/`D2` lead among learnable LPS models.*

### Signal-Processing Deep Dive & Measured Noise Robustness
![2D-FFT & ModReLU Ablations](results/polsar_sf/polsar_sf_60ep/plots/fig7_signal_processing_ablations.png)
![Measured Multi-SNR Noise Robustness](results/polsar_sf/polsar_sf_60ep/plots/fig4_noise_robustness_real.png)

---

## Limitations
- **Coupled Changes in `ChebyPolyDec`:** `ChebyPolyDec` simultaneously introduces radial `tanh` compression and a tensor-product Chebyshev basis; without a normalized-monomial control experiment, their individual contributions cannot be isolated.
- **Unconstrained Learned Weights:** While Chebyshev basis features are bounded in $[-1, 1]$, the learned linear weights remain unconstrained, so numerical instability is not theoretically ruled out in all settings.
- **Scale, Seeds & Generalization:** Experiments use 3 random seeds, a compact ~48k-parameter 2-stage architecture, and a single geographical C-band scene (RADARSAT-2 San Francisco).
- **Symmetry & Noise Scope:** Equivariance guarantees apply to circular shifts under unique maximum phase scores (LPS can still encounter ties in theory); complex AWGN is a controlled synthetic corruption test rather than a full physical model of multiplicative SAR speckle.

---

## Quick Reproduction Guide

```bash
# 1. Install pinned dependencies (Python 3.11 recommended) & run all 107 automated unit tests
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pytest -q

# 2. Fetch real RADARSAT-2 San Francisco PolSAR T3 data into gitignored data/
git clone --depth 1 --filter=blob:none --sparse [https://github.com/Bigice-Zhang/PolSAR-Datasets.git](https://github.com/Bigice-Zhang/PolSAR-Datasets.git) data/polsar_raw
git -C data/polsar_raw sparse-checkout set "RADARSAT-2 San Francisco"

# 3. Verify numerically invertible PolSAR loader & generate dataset overview figure
python src/polsar_data.py

# 4. Train all 17 variants x 3 seeds (51 runs, ~76 min on RTX 3050 6GB; crash-resumable)
python run_polsar_experiments.py --epochs 60 --seeds 42 43 44 --batch 64 --lr 2e-3 --tag polsar_sf_60ep

# 5. Evaluate all checkpoints, generate all CSVs & 10 figures, and rebuild slides
python evaluate_polsar.py --tag polsar_sf_60ep
python evaluate_cheby_addon.py
python presentation/prepare_all_assets.py
python presentation/build_revised_deck.py
```

---

## References
- Q. Gabot et al., *Shift-Equivariant Complex-Valued Convolutional Neural Networks*, IEEE/CVF WACV 2026 (pp. 2575–2584, arXiv:2511.21250). Reference repo: https://github.com/QuentinGABOT/Equivariant_CVNN
- R. Rojas-Gomez et al., *Learnable Polyphase Sampling for Shift Invariant and Equivariant Convolutional Networks*, NeurIPS 2022.
- A. Chaman and I. Dokmanić, *Truly Shift-Invariant Convolutional Neural Networks*, IEEE/CVF CVPR 2021.
- R. Zhang, *Making Convolutional Networks Shift-Invariant Again*, ICML 2019.
- C. Trabelsi et al., *Deep Complex Networks*, ICLR 2018.
- M. Arjovsky, A. Shah, and Y. Bengio, *Unitary Evolution Recurrent Neural Networks*, ICML 2016.
- S. R. Cloude and E. Pottier, *An Entropy Based Classification Scheme for Land Applications of Polarimetric SAR*, IEEE TGRS 1997 / 2002.
- X. Liu et al., *PolSF: PolSAR Image Datasets on San Francisco*, ICIS 2022.
- J. C. Mason and D. C. Handscomb, *Chebyshev Polynomials*, Chapman & Hall/CRC, 2002.
- Dataset mirror: https://github.com/Bigice-Zhang/PolSAR-Datasets (RADARSAT-2 San Francisco $\mathbf{T}_3$).
