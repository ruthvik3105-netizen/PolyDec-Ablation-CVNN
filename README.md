# Shift-Equivariant Complex-Valued Autoencoders for Polarimetric SAR Reconstruction

**AI31203: Signal Processing Foundations for AI and ML — Revised Course Project**
*Department of Artificial Intelligence, Indian Institute of Technology Kharagpur*
*Team: M B Thejesshwar | Ruthvik Devarakonda | Saichandan*

Based on **Gabot et al., *Shift-Equivariant Complex-Valued Convolutional Neural Networks* (IEEE/CVF WACV 2026)**, this repository implements and systematically extends complex-valued Learnable Polyphase Sampling (LPS) on real full-polarimetric **RADARSAT-2 San Francisco C-band SAR ($\mathbf{T}_3$)** imagery across **17 controlled variants × 3 seeds = 51 GPU runs** and **107 automated unit tests**.

---

## Key Contributions & Verified Findings

1. **Full Complex & Shift-Equivariant PolSAR Benchmark (51 Runs):**
   - Evaluates non-equivariant (`Strided`, `LPF`), real-valued (`Dual-RVNN`), handcrafted (`APS`), and learnable complex LPS projections (`Norm`, `PolyDec D1–D6`, `MLP`, and our proposed `ChebyPolyDec`) on **2,240 leak-free macro-tile patches** (`1,568` train / `352` val / `320` test) of real `1800×1380` RADARSAT-2 San Francisco $\mathbf{T}_3$ data.
   - Full CVNN (`ChebyPolyDec D3`, `47.6k` params) cuts Test MSE by **−49.4%**, reduces off-diagonal complex Phase MAE by **−21.3°**, and boosts Cloude-Pottier $H-\alpha$ Macro F1 by **+8.3%** over parameter-matched `Dual-RVNN` (`50.1k` params).
   - Every single one of the **42 learnable LPS runs** achieves exact **`0.00%` circular shift error** ($\le 0.0046\%$ across 80,640 shift evaluations), eliminating both non-equivariant shift error (`Strided: 23.6% max`, `LPF: 10.5% max`) and handcrafted `APS`'s real-world homogeneous ocean near-tie flip (`12.75% max` in seed 42).

2. **Discovery of Stage-2 Monomial Explosion & Proposed `ChebyPolyDec` Fix (0 Extra Params):**
   - Probing Gabot et al.'s unnormalized `PolyDec` (`D2–D6`) reveals a **7-order exponential explosion** in Stage-2 phase-centered logit contributions (`O1: 0.089 → O6: 1.90×10⁶`), degrading `D3` MSE by **+15.7%**.
   - Grounded in orthogonal basis theory, we introduce **`ChebyPolyDec`** (`src/projection.py`): phase-preserving radial unit-disk compression $\tilde{z} = \frac{\tanh(\vert{}z\vert{})}{\vert{}z\vert{}+\varepsilon} z \in \mathbb{D}$ followed by orthogonal 2D Chebyshev polynomials $T_i(\tilde{a}) T_{m-i}(\tilde{b}) \in [-1, 1]$ with **identical parameter count** to `PolyDec`.
   - **`ChebyPolyDec` wins 12/12 paired runs** over raw `PolyDec` (`D2: −5.8%`, `D3: −13.7%`, `D4: −9.6%`, `D6: −4.2%`), cuts peak Stage-2 logit scale by **$10.2\times 10^6\times$** (`1.90×10⁶ → 0.186`), and recovers the full equivariant performance ceiling (`0.0570 MSE`, `28.10°` Phase MAE, `53.63%` $H-\alpha$ F1) at exact `0.00%` shift error.

3. **AI31203 Signal-Processing Deep Dives:**
   - **Phase-Preserving Activation:** `modReLU` (Type B) cuts MSE by **−37.9%** and Phase MAE by **−13.6°** over phase-distorting `Split-ReLU` (Type A).
   - **2D-FFT Spectral Proof of Gabot et al. Sec. 4.4:** Radial 2D-FFT power spectra show fixed post-upsampling LPF carves a half-Nyquist ($\omega = \pi/2$) notch (high-frequency log-power `2.02 → 0.47`), explaining why unblurred adaptive complex decoding excels on clean SAR while LPF crosses over only under extreme `0 dB` complex AWGN.

![ChebyPolyDec vs Raw PolyDec Breakthrough](results/polsar_sf/polsar_sf_60ep/plots/fig9_cheby_vs_polydec.png)

---

## Verified Benchmark Summary (320 Real San Francisco Test Patches, 3-Seed Mean ± Std)

| Model Variant | Domain | Params (+Proj) | Test MSE (↓) | PSNR (dB) | Phase MAE (°) | $H-\alpha$ OA / F1 (%) | Cr. S. Mean / Max (↓) |
|---|:---:|---:|---:|---:|---:|---:|---:|
| CVNN Strided | $\mathbb{C}$ | 40,620 (+0) | `0.0560 ± 0.0007` | 12.99 | 27.97° | 71.58 / 53.70 | 11.63% / 23.61% |
| CVNN LPF (BlurPool) | $\mathbb{C}$ | 40,620 (+0) | `0.1110 ± 0.0019` | 10.02 | 37.13° | 69.93 / 48.52 | 5.61% / 10.47% |
| Dual-RVNN (LPS) | $\mathbb{R}$ | 50,083 (+0) | `0.1126 ± 0.0011` | 9.96 | 49.44° | 66.47 / 45.11 | **0.00% / 0.00%** |
| CVNN APS | $\mathbb{C}$ | 40,620 (+0) | `0.0567 ± 0.0005` | 12.93 | 28.14° | 71.31 / 53.40 | 0.01% / 4.25%* |
| LPS Norm | $\mathbb{C}$ | 47,616 (+0) | `0.0584 ± 0.0017` | 12.80 | 28.53° | 71.16 / 53.11 | **0.00% / 0.00%** |
| LPS PolyDec D1 | $\mathbb{C}$ | 47,622 (+6) | `0.0570 ± 0.0014` | 12.91 | 28.16° | 71.36 / 53.46 | **0.00% / 0.00%** |
| LPS PolyDec D2 | $\mathbb{C}$ | 47,628 (+12) | `0.0606 ± 0.0013` | 12.65 | 29.25° | 70.96 / 52.81 | **0.00% / 0.00%** |
| LPS PolyDec D3 | $\mathbb{C}$ | 47,636 (+20) | `0.0660 ± 0.0030` | 12.28 | 30.89° | 70.47 / 51.96 | **0.00% / 0.00%** |
| LPS PolyDec D4 | $\mathbb{C}$ | 47,646 (+30) | `0.0631 ± 0.0040` | 12.47 | 30.13° | 70.85 / 52.40 | **0.00% / 0.00%** |
| LPS PolyDec D6 | $\mathbb{C}$ | 47,672 (+56) | `0.0595 ± 0.0017` | 12.72 | 29.07° | 71.28 / 53.22 | **0.00% / 0.00%** |
| LPS MLP | $\mathbb{C}$ | 47,746 (+130) | `0.0572 ± 0.0012` | 12.90 | 28.21° | 71.43 / 53.49 | **0.00% / 0.00%** |
| D2 (Split-ReLU) | $\mathbb{C}$ | 47,516 (+12) | `0.0975 ± 0.0027` | 10.58 | 42.84° | 68.66 / 48.35 | **0.00% / 0.00%** |
| D2 (+Post-LPF) | $\mathbb{C}$ | 47,628 (+12) | `0.0909 ± 0.0041` | 10.88 | 34.15° | 70.86 / 50.44 | **0.00% / 0.00%** |
| **ChebyPolyDec D2 (Ours)** | $\mathbb{C}$ | 47,628 (+12) | `0.0570 ± 0.0015` | 12.91 | **28.10°** | **71.40 / 53.63** | **0.00% / 0.00%** |
| **ChebyPolyDec D3 (Ours)** | $\mathbb{C}$ | 47,636 (+20) | **`0.0570 ± 0.0017`** | **12.91** | 28.12° | 71.39 / 53.42 | **0.00% / 0.00%** |
| **ChebyPolyDec D4 (Ours)** | $\mathbb{C}$ | 47,646 (+30) | `0.0571 ± 0.0019` | 12.91 | 28.15° | 71.42 / 53.32 | **0.00% / 0.00%** |
| **ChebyPolyDec D6 (Ours)** | $\mathbb{C}$ | 47,672 (+56) | `0.0570 ± 0.0019` | 12.91 | 28.13° | 71.39 / 53.62 | **0.00% / 0.00%** |

*\*APS hit a single homogeneous ocean patch near-tie flip (`12.75% max` in seed 42); all 42 LPS runs achieved $\le 0.0046\%$ max error.*

### Signal-Processing Deep Dive & Measured Noise Robustness
![2D-FFT & ModReLU Ablations](results/polsar_sf/polsar_sf_60ep/plots/fig7_signal_processing_ablations.png)
![Measured Multi-SNR Noise Robustness](results/polsar_sf/polsar_sf_60ep/plots/fig4_noise_robustness_real.png)

---

## Repository Structure

```text
PolyDec-Ablation-CVNN/
├── src/
│   ├── polsar_data.py        # RADARSAT-2 San Francisco T3 loader, invertible compression, Pauli RGB & H-alpha
│   ├── polsar_models.py      # 2-stage symmetric CVNNs, ModReLU, CircularLPF2d, APS, Dual-RVNN (17 variants)
│   ├── projection.py         # NormProjection, PolyDec (Eq. 13), MLPProjection (Eq. 14), & ChebyPolyDec (Ours)
│   ├── sampling.py           # Circular ComplexConv2d, polyphase_components, PolyphaseDownsample/Upsample
│   ├── model.py              # Original 1-stage ComplexAutoencoder (preserved for unit test compatibility)
│   └── metrics.py            # Complex MSE, circular shift equivariance error, seeded complex AWGN
├── analysis/
│   ├── coefficient_analysis.py  # PolyDec coefficient inspection & forward-hook logit contribution probing
│   └── order_importance.py      # Inference-only polynomial order masking & truncation interventions
├── tests/                    # 107 passing automated pytest unit tests
├── results/polsar_sf/polsar_sf_60ep/
│   ├── summary.csv, clean_metrics.csv, paired_deltas.csv, noise_summary.csv, spectral_aliasing.csv, ...
│   └── plots/                # All 10 verified 240-DPI matplotlib figures (fig0..fig9)
├── presentation/
│   ├── AI31203_Revised_Project_Presentation.pdf   # Final 18-slide revised presentation (PDF)
│   ├── AI31203_Revised_Project_Presentation.pptx  # Editable PowerPoint source
│   ├── prepare_all_assets.py                      # Renders LaTeX equations, diagrams, & polished plots
│   └── build_revised_deck.py                      # Auto-generates slides directly from verified CSVs
├── run_polsar_experiments.py # Crash-resumable GPU trainer for all 17 variants x 3 seeds (51 runs)
├── evaluate_polsar.py        # Comprehensive test evaluation (MSE, Phase MAE, H-alpha, AWGN, 2D-FFT, Orders)
└── evaluate_cheby_addon.py   # ChebyPolyDec evaluation, paired per-seed statistics & fig9 generator
```

---

## Quick Reproduction Guide

```bash
# 1. Install dependencies & run all 107 automated unit tests
pip install -r requirements.txt
python -m pytest -q

# 2. Fetch real RADARSAT-2 San Francisco PolSAR T3 data (sparse checkout into gitignored data/)
git clone --depth 1 --filter=blob:none --sparse [https://github.com/Bigice-Zhang/PolSAR-Datasets.git](https://github.com/Bigice-Zhang/PolSAR-Datasets.git) data/polsar_raw
git -C data/polsar_raw sparse-checkout set "RADARSAT-2 San Francisco"

# 3. Verify lossless PolSAR loader & generate dataset overview figure
python src/polsar_data.py

# 4. Train all 17 variants x 3 seeds (51 runs, ~76 min on RTX 3050 6GB; crash-resumable)
python run_polsar_experiments.py --epochs 60 --seeds 42 43 44 --batch 64 --lr 2e-3 --tag polsar_sf_60ep

# 5. Evaluate all checkpoints, generate all CSVs & 10 publication-grade plots, and rebuild slides
python evaluate_polsar.py --tag polsar_sf_60ep
python evaluate_cheby_addon.py
python presentation/prepare_all_assets.py
python presentation/build_revised_deck.py
```

---

## References

- **Primary Paper:** Q. Gabot et al., *Shift-Equivariant Complex-Valued Convolutional Neural Networks*, IEEE/CVF WACV 2026 (pp. 2575–2584, arXiv:2511.21250). Official repo: `QuentinGABOT/Equivariant_CVNN`.
- **Real PolSAR Dataset:** RADARSAT-2 San Francisco C-band Full-Polarimetric Coherency Matrix ($\mathbf{T}_3$, 1800×1380), PolSF benchmark family (Liu et al., ICIS 2022), distributed via `Bigice-Zhang/PolSAR-Datasets`.
