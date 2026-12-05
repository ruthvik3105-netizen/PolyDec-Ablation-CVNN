"""Comprehensive evaluation & publication-grade matplotlib plotting for PolSAR checkpoints."""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analysis.coefficient_analysis import capture_polydec_logits, coefficient_rows, order_contributions
from analysis.order_importance import evaluate_order_importance
from src.metrics import add_noise, dataset_mse, shift_error
from src.polsar_data import (
    classification_oa_f1,
    cloude_pottier_h_alpha,
    decompress_t3,
    get_polsar_splits,
    offdiag_phase_mae_deg,
    t3_to_pauli_rgb,
)
from src.polsar_models import ALL_VARIANTS, build_benchmark_model
from src.projection import PolyDec
from src.utils import write_csv

DISPLAY_NAMES = {
    "strided": "CVNN Strided",
    "lpf": "CVNN LPF",
    "dual_rvnn": "Dual-RVNN (LPS)",
    "aps": "CVNN APS",
    "norm": "LPS Norm",
    "d1": "LPS PolyDec D1",
    "d2": "LPS PolyDec D2",
    "d3": "LPS PolyDec D3",
    "d4": "LPS PolyDec D4",
    "d6": "LPS PolyDec D6",
    "mlp": "LPS MLP",
    "d2_splitrelu": "D2 (Split-ReLU)",
    "d2_postlpf": "D2 (+Post-LPF)",
}

SHORT_NAMES = {
    "strided": "Strided",
    "lpf": "LPF",
    "dual_rvnn": "Dual-\nRVNN",
    "aps": "APS",
    "norm": "Norm",
    "d1": "D1",
    "d2": "D2",
    "d3": "D3",
    "d4": "D4",
    "d6": "D6",
    "mlp": "MLP",
    "d2_splitrelu": "D2\nSplitReLU",
    "d2_postlpf": "D2\n+PostLPF",
}


@torch.no_grad()
def predict_all(model: torch.nn.Module, x: torch.Tensor, batch: int, device: str) -> torch.Tensor:
    outs = []
    for i in range(0, len(x), batch):
        outs.append(model(x[i:i + batch].to(device)).cpu())
    return torch.cat(outs, dim=0)


def radial_fft_profile(x_complex: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (2D mean log power spectrum (H,W), radial freqs in [0,1], radial mean log power)."""
    # x_complex: (N, C, H, W)
    spec = np.fft.fftshift(np.fft.fft2(x_complex, axes=(-2, -1)), axes=(-2, -1))
    power2d = np.mean(np.abs(spec) ** 2, axis=(0, 1))
    log2d = np.log10(1.0 + power2d)

    h, w = power2d.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = min(cy, cx)
    bins = np.arange(0, max_r + 1)
    rad_vals = []
    for r in range(max_r):
        m = (rr >= r) & (rr < r + 1)
        rad_vals.append(float(np.log10(1.0 + power2d[m].mean())))
    freqs = (np.arange(max_r) + 0.5) / float(max_r)
    return log2d, freqs, np.array(rad_vals)


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="polsar_sf_60ep")
    args = parser.parse_args()

    set_pub_style()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = Path("checkpoints/polsar_sf") / args.tag
    res_dir = Path("results/polsar_sf") / args.tag
    plot_dir = res_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Copy dataset overview into run plots folder if present
    ov_src = Path("results/polsar_sf/plots/dataset_overview.png")
    if ov_src.exists():
        shutil.copy2(ov_src, plot_dir / "fig0_dataset_overview.png")

    paths = sorted(
        path for path in ckpt_dir.glob("*.pt")
        if path.stem.rsplit("_seed", 1)[0] in DISPLAY_NAMES
    )
    if not paths:
        raise SystemExit(f"No checkpoints found in {ckpt_dir}")

    _, val_x, test_x, meta = get_polsar_splits()
    scale, rms = meta["scale"], meta["rms"]
    test_np = test_x.numpy()
    test_phys = decompress_t3(test_np, scale=scale, rms=rms)
    _, _, true_zones = cloude_pottier_h_alpha(test_phys)
    true_power = float(np.mean(np.abs(test_np) ** 2))

    # Pick richest mixed urban+coastline test patch for qualitative figures
    pauli_var = np.var(test_phys[:, :3].real, axis=(2, 3)).sum(axis=1)
    # Use 90th-percentile-ish high-contrast patch (avoids extreme single corner-reflector outlier)
    best_patch_idx = int(np.argsort(pauli_var)[int(0.88 * len(pauli_var))])

    SNRS = [None, 30, 20, 10, 0]
    noisy_sets = {
        snr: (test_x if snr is None else add_noise(test_x, snr, seed=2000 + snr))
        for snr in SNRS
    }

    clean_rows, noise_rows, coef_rows, contrib_rows, imp_rows, curves_rows = [], [], [], [], [], []
    seed42_preds = {}
    seed42_models = {}

    print(f"Evaluating {len(paths)} checkpoints on {len(test_x)} real San Francisco PolSAR test patches ({device})...\n")

    for path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg, variant, seed = ck["cfg"], ck["variant"], ck["seed"]
        model = build_benchmark_model(variant, in_channels=cfg["channels"], base_channels=cfg["base_channels"])
        model.load_state_dict(ck["state"])
        model.to(device).eval()

        curves_rows.extend(ck["history"])

        # 1. Clean predictions & physical polarimetric metrics
        pred_t = predict_all(model, test_x, batch=cfg["batch"], device=device)
        pred_np = pred_t.numpy()
        mse = float(np.mean(np.abs(pred_np - test_np) ** 2))
        mag_mse = float(np.mean((np.abs(pred_np) - np.abs(test_np)) ** 2))
        psnr = float(10.0 * np.log10(true_power / max(mse, 1e-12)))
        phase_mae = offdiag_phase_mae_deg(pred_np, test_np)

        pred_phys = decompress_t3(pred_np, scale=scale, rms=rms)
        _, _, pred_zones = cloude_pottier_h_alpha(pred_phys)
        h_oa, h_f1 = classification_oa_f1(pred_zones, true_zones)

        # 2. Exact circular shift equivariance error (relative L2 %)
        sh_mean, sh_max = shift_error(model, test_x, batch=cfg["batch"])
        times = [r["seconds"] for r in ck["history"]]
        sec_ep = float(np.mean(times[1:] if len(times) > 1 else times))

        clean_rows.append(dict(
            variant=variant, seed=seed, test_mse=mse, mag_mse=mag_mse, psnr_db=psnr,
            phase_mae_deg=phase_mae, h_alpha_oa=h_oa, h_alpha_f1=h_f1,
            shift_err_mean_pct=sh_mean * 100.0, shift_err_max_pct=sh_max * 100.0,
            total_params=ck["total_params"], proj_params=ck["proj_params"],
            seconds_per_epoch=sec_ep, best_epoch=ck["best_epoch"],
        ))

        # 3. Multi-SNR noise robustness (clean, 30, 20, 10, 0 dB)
        for snr in SNRS:
            n_pred = pred_np if snr is None else predict_all(model, noisy_sets[snr], batch=cfg["batch"], device=device).numpy()
            n_mse = float(np.mean(np.abs(n_pred - test_np) ** 2))
            if snr is None:
                n_oa, n_f1 = h_oa, h_f1
            else:
                _, _, nz = cloude_pottier_h_alpha(decompress_t3(n_pred, scale=scale, rms=rms))
                n_oa, n_f1 = classification_oa_f1(nz, true_zones)
            noise_rows.append(dict(
                variant=variant, seed=seed, snr_db="clean" if snr is None else snr,
                mse=n_mse, h_alpha_oa=n_oa, h_alpha_f1=n_f1,
            ))

        # 4. PolyDec coefficient, logit contribution & inference-time order importance
        has_polydec = any(isinstance(m, PolyDec) for m in model.modules())
        if has_polydec:
            with capture_polydec_logits(model) as captured:
                dataset_mse(model, test_x, batch=cfg["batch"])
            for name, module in model.named_modules():
                if isinstance(module, PolyDec) and captured.get(name):
                    logits = torch.cat(captured[name], dim=0)
                    stage = "stage1" if "down1" in name else "stage2"
                    for r in coefficient_rows(module):
                        coef_rows.append(dict(variant=variant, seed=seed, stage=stage, module=name, **r))
                    for r in order_contributions(module, logits):
                        contrib_rows.append(dict(variant=variant, seed=seed, stage=stage, module=name, **r))

            def _eval_mse(m):
                return dataset_mse(m, test_x, batch=cfg["batch"])

            for r in evaluate_order_importance(model, _eval_mse, include_truncation=True):
                imp_rows.append(dict(variant=variant, seed=seed, **r))

        if seed == 42:
            seed42_preds[variant] = pred_np
            seed42_models[variant] = model
        else:
            del model

        print(f"  {variant:13s} s{seed} | MSE={mse:.5f} | PSNR={psnr:5.2f}dB | PhaseMAE={phase_mae:5.2f}deg | H-a OA={h_oa:5.2f}% F1={h_f1:5.2f}% | CrS={sh_max*100:.4f}%")

    # Build ordered summary tables
    variants_present = [v for v in ALL_VARIANTS if any(r["variant"] == v for r in clean_rows)]
    summary_rows = []
    for v in variants_present:
        rows = [r for r in clean_rows if r["variant"] == v]
        s = dict(variant=v, label=DISPLAY_NAMES[v], seeds=len(rows),
                 total_params=rows[0]["total_params"], proj_params=rows[0]["proj_params"])
        for k in ["test_mse", "mag_mse", "psnr_db", "phase_mae_deg", "h_alpha_oa", "h_alpha_f1",
                  "shift_err_mean_pct", "shift_err_max_pct", "seconds_per_epoch"]:
            arr = np.array([r[k] for r in rows], dtype=np.float64)
            s[k + "_mean"] = float(arr.mean())
            s[k + "_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        summary_rows.append(s)

    noise_summary = []
    snr_labels = ["clean", 30, 20, 10, 0]
    for v in variants_present:
        for sl in snr_labels:
            rows = [r for r in noise_rows if r["variant"] == v and r["snr_db"] == sl]
            mses = np.array([r["mse"] for r in rows])
            oas = np.array([r["h_alpha_oa"] for r in rows])
            noise_summary.append(dict(
                variant=v, snr_db=sl,
                mse_mean=float(mses.mean()), mse_std=float(mses.std(ddof=1)) if len(mses) > 1 else 0.0,
                h_alpha_oa_mean=float(oas.mean()), h_alpha_oa_std=float(oas.std(ddof=1)) if len(oas) > 1 else 0.0,
            ))

    # 2D-FFT spectral analysis (Signal Processing deep dive)
    spec_variants = ["strided", "lpf", "d2", "d2_postlpf", "d1", "dual_rvnn"]
    gt_log2d, freqs, gt_rad = radial_fft_profile(test_np)
    spec_profiles = {"ground_truth": (gt_log2d, gt_rad)}
    spec_rows = []
    hf_mask = freqs >= 0.5
    gt_hf = float(gt_rad[hf_mask].mean())
    for v in spec_variants:
        if v in seed42_preds:
            l2d, _, rad = radial_fft_profile(seed42_preds[v])
            spec_profiles[v] = (l2d, rad)
            spec_rows.append(dict(
                variant=v, label=DISPLAY_NAMES[v],
                hf_log_power_mean=float(rad[hf_mask].mean()),
                hf_log_power_err=float(rad[hf_mask].mean() - gt_hf),
                full_spec_l1_err=float(np.mean(np.abs(rad - gt_rad))),
            ))

    # Write all CSVs
    write_csv(res_dir / "clean_metrics.csv", clean_rows)
    write_csv(res_dir / "summary.csv", summary_rows)
    write_csv(res_dir / "noise_metrics.csv", noise_rows)
    write_csv(res_dir / "noise_summary.csv", noise_summary)
    write_csv(res_dir / "coefficients.csv", coef_rows)
    write_csv(res_dir / "order_contributions.csv", contrib_rows)
    write_csv(res_dir / "order_importance.csv", imp_rows)
    write_csv(res_dir / "spectral_aliasing.csv", spec_rows)

    print("\n================ FINAL SUMMARY TABLE (Mean +/- Std over 3 Seeds) ================")
    print(f"{'Variant':16s} | {'Params':>6s} | {'Test MSE':>15s} | {'Phase MAE':>11s} | {'H-a OA (%)':>12s} | {'H-a F1 (%)':>12s} | {'Shift Err%':>10s}")
    print("-" * 98)
    for r in summary_rows:
        print(
            f"{r['label']:16s} | {r['total_params']:6d} | "
            f"{r['test_mse_mean']:.5f}+/-{r['test_mse_std']:.5f} | "
            f"{r['phase_mae_deg_mean']:5.2f}+/-{r['phase_mae_deg_std']:4.2f} | "
            f"{r['h_alpha_oa_mean']:5.2f}+/-{r['h_alpha_oa_std']:4.2f} | "
            f"{r['h_alpha_f1_mean']:5.2f}+/-{r['h_alpha_f1_std']:4.2f} | "
            f"{r['shift_err_mean_pct_mean']:6.3f}% / {r['shift_err_max_pct_mean']:6.2f}%"
        )

    # =========================================================================
    # PUBLICATION-GRADE MATPLOTLIB FIGURES (300 DPI, 100% REAL MEASURED DATA)
    # =========================================================================
    by_v = {r["variant"]: r for r in summary_rows}

    def _bar_color(v):
        if v in ("strided", "lpf"):
            return "#C0392B"  # Non-equivariant (red)
        if v == "dual_rvnn":
            return "#7F8C8D"  # Real-valued (gray)
        if v in ("aps", "norm"):
            return "#2980B9"  # Equivariant baselines (blue)
        if v in ("d1", "d2", "d3", "d4", "d6"):
            return "#16A085"  # PolyDec sweep (teal)
        if v == "mlp":
            return "#8E44AD"  # MLP (purple)
        return "#D35400"      # Signal processing ablations (orange)

    # --- FIG 1: Core Benchmark Comparison (MSE, H-alpha OA, Circular Shift Error) ---
    core_order = ["strided", "lpf", "dual_rvnn", "aps", "norm", "d1", "d2", "d3", "d4", "d6", "mlp"]
    core_order = [v for v in core_order if v in by_v]
    x_pos = np.arange(len(core_order))
    cols = [_bar_color(v) for v in core_order]
    x_lbls = [SHORT_NAMES[v] for v in core_order]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=240)
    # Panel A: Test MSE
    vals = [by_v[v]["test_mse_mean"] for v in core_order]
    errs = [by_v[v]["test_mse_std"] for v in core_order]
    axes[0].bar(x_pos, vals, yerr=errs, color=cols, capsize=3, alpha=0.9, edgecolor="black", lw=0.5)
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(x_lbls, rotation=25, ha="right")
    axes[0].set_ylabel("Complex Test MSE (↓)")
    axes[0].set_title("A. Complex Reconstruction MSE")
    # Panel B: H-alpha OA
    vals = [by_v[v]["h_alpha_oa_mean"] for v in core_order]
    errs = [by_v[v]["h_alpha_oa_std"] for v in core_order]
    axes[1].bar(x_pos, vals, yerr=errs, color=cols, capsize=3, alpha=0.9, edgecolor="black", lw=0.5)
    axes[1].set_xticks(x_pos); axes[1].set_xticklabels(x_lbls, rotation=25, ha="right")
    axes[1].set_ylabel("Cloude-Pottier $H-\\alpha$ OA (%) (↑)")
    axes[1].set_ylim(max(0, min(vals) - 8), min(100, max(vals) + 4))
    axes[1].set_title("B. Polarimetric $H-\\alpha$ Preservation")
    # Panel C: Circular Shift Error
    vals = [by_v[v]["shift_err_mean_pct_mean"] for v in core_order]
    axes[2].bar(x_pos, vals, color=cols, alpha=0.9, edgecolor="black", lw=0.5)
    axes[2].set_xticks(x_pos); axes[2].set_xticklabels(x_lbls, rotation=25, ha="right")
    axes[2].set_ylabel("Mean Circular Shift Error Cr. S. (%) (↓)")
    axes[2].set_title("C. Shift Equivariance Verification")
    for idx, val in enumerate(vals):
        txt = "0.00%" if val < 1e-3 else f"{val:.1f}%"
        axes[2].text(idx, val + max(vals) * 0.025, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    from matplotlib.patches import Patch
    legend_elems = [
        Patch(facecolor="#C0392B", label="Non-Equivariant CVNN"),
        Patch(facecolor="#7F8C8D", label="Dual-RVNN (LPS)"),
        Patch(facecolor="#2980B9", label="Equiv. CVNN (APS/Norm)"),
        Patch(facecolor="#16A085", label="LPS PolyDec (D1–D6)"),
        Patch(facecolor="#8E44AD", label="LPS MLP"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), frameon=False, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(plot_dir / "fig1_benchmark_comparison.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 2: PolyDec Projection Complexity Trade-off (APS -> Norm -> D1..D6 -> MLP) ---
    proj_order = ["aps", "norm", "d1", "d2", "d3", "d4", "d6", "mlp"]
    proj_order = [v for v in proj_order if v in by_v]
    px = np.arange(len(proj_order))
    plbls = [f"{SHORT_NAMES[v]}\n(+{by_v[v]['proj_params']})" for v in proj_order]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=240)
    mse_m = [by_v[v]["test_mse_mean"] for v in proj_order]
    mse_s = [by_v[v]["test_mse_std"] for v in proj_order]
    oa_m = [by_v[v]["h_alpha_oa_mean"] for v in proj_order]
    oa_s = [by_v[v]["h_alpha_oa_std"] for v in proj_order]
    ax1 = axes[0]
    l1 = ax1.errorbar(px, mse_m, yerr=mse_s, marker="o", lw=2, capsize=4, color="#16A085", label="Test MSE (↓)")
    ax1.set_xticks(px); ax1.set_xticklabels(plbls)
    ax1.set_ylabel("Complex Test MSE (↓)", color="#16A085")
    ax1.tick_params(axis="y", labelcolor="#16A085")
    ax1.set_title("A. Reconstruction MSE & $H-\\alpha$ OA vs Projection")
    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    l2 = ax1b.errorbar(px, oa_m, yerr=oa_s, marker="s", lw=2, ls="--", capsize=4, color="#2C3E50", label="$H-\\alpha$ OA % (↑)")
    ax1b.set_ylabel("$H-\\alpha$ OA (%) (↑)", color="#2C3E50")
    ax1b.tick_params(axis="y", labelcolor="#2C3E50")
    ax1.legend([l1, l2], ["Test MSE (↓)", "$H-\\alpha$ OA % (↑)"], loc="upper right")

    ph_m = [by_v[v]["phase_mae_deg_mean"] for v in proj_order]
    ph_s = [by_v[v]["phase_mae_deg_std"] for v in proj_order]
    tm_m = [by_v[v]["seconds_per_epoch_mean"] for v in proj_order]
    tm_s = [by_v[v]["seconds_per_epoch_std"] for v in proj_order]
    ax2 = axes[1]
    l3 = ax2.errorbar(px, ph_m, yerr=ph_s, marker="o", lw=2, capsize=4, color="#8E44AD", label="Off-Diag Phase MAE (°) (↓)")
    ax2.set_xticks(px); ax2.set_xticklabels(plbls)
    ax2.set_ylabel("Off-Diagonal Phase MAE (°) (↓)", color="#8E44AD")
    ax2.tick_params(axis="y", labelcolor="#8E44AD")
    ax2.set_title("B. Complex Phase Error & Epoch Latency")
    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    l4 = ax2b.errorbar(px, tm_m, yerr=tm_s, marker="^", lw=2, ls="--", capsize=4, color="#D35400", label="Train Time (s/epoch)")
    ax2b.set_ylabel("Seconds / Epoch on RTX 3050", color="#D35400")
    ax2b.tick_params(axis="y", labelcolor="#D35400")
    ax2.legend([l3, l4], ["Off-Diag Phase MAE (°)", "Time / Epoch (s)"], loc="upper left")

    plt.tight_layout()
    plt.savefig(plot_dir / "fig2_polydec_degree_tradeoff.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 3: Convergence Curves (Real 60-Epoch Val MSE) ---
    curve_list = ["dual_rvnn", "lpf", "d2_splitrelu", "d2_postlpf", "norm", "d1", "d2", "d3", "d6", "mlp"]
    curve_styles = {
        "dual_rvnn": ("#7F8C8D", "--"), "lpf": ("#C0392B", ":"),
        "d2_splitrelu": ("#E67E22", "-."), "d2_postlpf": ("#D35400", "--"),
        "norm": ("#2980B9", "-"), "d1": ("#16A085", "-"),
        "d2": ("#1ABC9C", "--"), "d3": ("#27AE60", ":"),
        "d6": ("#2C3E50", "-."), "mlp": ("#8E44AD", "-"),
    }
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=240)
    epochs_all = sorted({r["epoch"] for r in curves_rows})
    for v in curve_list:
        if v not in by_v:
            continue
        means, stds = [], []
        for ep in epochs_all:
            vals = [r["val_mse"] for r in curves_rows if r["variant"] == v and r["epoch"] == ep]
            means.append(np.mean(vals)); stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        means, stds = np.array(means), np.array(stds)
        c, ls = curve_styles[v]
        ax.plot(epochs_all, means, label=DISPLAY_NAMES[v], color=c, ls=ls, lw=2.0)
        ax.fill_between(epochs_all, np.maximum(means - stds, 1e-4), means + stds, color=c, alpha=0.12)
    ax.set_yscale("log")
    ax.set_xlabel("Training Epoch (AdamW + Cosine LR, Gumbel $\\tau: 1.0 \\rightarrow 0.2$)")
    ax.set_ylabel("Validation Complex MSE (log scale)")
    ax.set_title("Validation Convergence on Real RADARSAT-2 San Francisco PolSAR (3-Seed Mean ± Std)")
    ax.legend(ncol=2, loc="upper right", framealpha=0.92)
    plt.tight_layout()
    plt.savefig(plot_dir / "fig3_convergence_curves.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 4: REAL Multi-SNR Noise Robustness (Direct Replacement for Scolded Slide 13) ---
    n_plot_vars = ["dual_rvnn", "lpf", "strided", "aps", "norm", "d1", "d2", "d4", "d6", "mlp"]
    n_colors = {
        "dual_rvnn": ("#7F8C8D", "s", "--"), "lpf": ("#C0392B", "^", ":"),
        "strided": ("#E74C3C", "v", "-."), "aps": ("#3498DB", "D", "--"),
        "norm": ("#1F618D", "o", "-"), "d1": ("#16A085", "o", "-"),
        "d2": ("#2ECC71", "s", "--"), "d4": ("#F39C12", "^", "-."),
        "d6": ("#2C3E50", "P", ":"), "mlp": ("#8E44AD", "*", "-"),
    }
    x_snr = np.arange(len(snr_labels))
    x_snr_lbl = ["Clean", "30 dB", "20 dB", "10 dB", "0 dB"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=240)
    for v in n_plot_vars:
        if v not in by_v:
            continue
        c, mk, ls = n_colors[v]
        rows = [next(r for r in noise_summary if r["variant"] == v and r["snr_db"] == sl) for sl in snr_labels]
        m_mse = np.array([r["mse_mean"] for r in rows])
        s_mse = np.array([r["mse_std"] for r in rows])
        m_oa = np.array([r["h_alpha_oa_mean"] for r in rows])
        s_oa = np.array([r["h_alpha_oa_std"] for r in rows])
        axes[0].plot(x_snr, m_mse, marker=mk, ls=ls, color=c, lw=1.9, ms=5.5, label=DISPLAY_NAMES[v])
        axes[0].fill_between(x_snr, np.maximum(m_mse - s_mse, 1e-4), m_mse + s_mse, color=c, alpha=0.10)
        axes[1].plot(x_snr, m_oa, marker=mk, ls=ls, color=c, lw=1.9, ms=5.5, label=DISPLAY_NAMES[v])
        axes[1].fill_between(x_snr, m_oa - s_oa, m_oa + s_oa, color=c, alpha=0.10)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x_snr); axes[0].set_xticklabels(x_snr_lbl)
    axes[0].set_xlabel("Input Complex AWGN SNR")
    axes[0].set_ylabel("Test Complex MSE vs Clean Target (log)")
    axes[0].set_title("A. Reconstruction MSE Under Complex AWGN (Measured)")
    axes[1].set_xticks(x_snr); axes[1].set_xticklabels(x_snr_lbl)
    axes[1].set_xlabel("Input Complex AWGN SNR")
    axes[1].set_ylabel("Cloude-Pottier $H-\\alpha$ OA (%)")
    axes[1].set_title("B. Polarimetric $H-\\alpha$ Resilience Under Noise (Measured)")
    axes[1].legend(loc="lower left", ncol=2, fontsize=8, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(plot_dir / "fig4_noise_robustness_real.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 5: Qualitative Real PolSAR Reconstruction (Pauli RGB + Error + Off-Diag Phase) ---
    qual_vars = ["dual_rvnn", "lpf", "d2_splitrelu", "norm", "d1", "mlp"]
    qual_vars = [v for v in qual_vars if v in seed42_preds]
    gt_p = test_np[best_patch_idx]
    gt_phys_p = test_phys[best_patch_idx]
    gt_rgb, vmax_rgb = t3_to_pauli_rgb(gt_phys_p)

    cols_q = [("Ground Truth", gt_p, gt_rgb)]
    for v in qual_vars:
        pr = seed42_preds[v][best_patch_idx]
        pr_rgb, _ = t3_to_pauli_rgb(decompress_t3(pr, scale=scale, rms=rms), vmax=vmax_rgb)
        cols_q.append((DISPLAY_NAMES[v], pr, pr_rgb))

    err_maps = [np.sqrt(np.mean(np.abs(pr - gt_p) ** 2, axis=0)) for _, pr, _ in cols_q]
    err_vmax = float(np.percentile(np.stack(err_maps[1:]), 99))

    fig, axes = plt.subplots(3, len(cols_q), figsize=(2.15 * len(cols_q), 6.5), dpi=220)
    for j, (title, arr, rgb) in enumerate(cols_q):
        axes[0, j].imshow(rgb)
        axes[0, j].set_title(title, fontsize=9, fontweight="bold")
        axes[0, j].axis("off")

        im_e = axes[1, j].imshow(err_maps[j], cmap="inferno", vmin=0, vmax=err_vmax)
        axes[1, j].axis("off")

        im_p = axes[2, j].imshow(np.angle(arr[3]), cmap="twilight", vmin=-np.pi, vmax=np.pi)
        axes[2, j].axis("off")
    axes[0, 0].text(-0.12, 0.5, "Pauli RGB", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right", fontweight="bold", fontsize=9.5)
    axes[1, 0].text(-0.12, 0.5, "Complex RMSE", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right", fontweight="bold", fontsize=9.5)
    axes[2, 0].text(-0.12, 0.5, "Phase $\\arg(T_{12})$", transform=axes[2, 0].transAxes, rotation=90, va="center", ha="right", fontweight="bold", fontsize=9.5)
    fig.colorbar(im_e, ax=axes[1, :].tolist(), fraction=0.015, pad=0.015, label="RMSE")
    fig.colorbar(im_p, ax=axes[2, :].tolist(), fraction=0.015, pad=0.015, label="Radians")
    fig.suptitle(f"Qualitative PolSAR Reconstruction (San Francisco Test Patch #{best_patch_idx})", fontsize=11.5, fontweight="bold", y=1.01)
    plt.savefig(plot_dir / "fig5_qualitative_polsar_recon.png", dpi=220, bbox_inches="tight")
    plt.close()

    # --- FIG 6: Visual Shift-Equivariance Proof |f(T(x)) - T(f(x))| for Shift (+3, +5) ---
    sh_vars = ["strided", "lpf", "aps", "d1", "d2"]
    sh_vars = [v for v in sh_vars if v in seed42_models]
    x_one = test_x[best_patch_idx:best_patch_idx + 1].to(device)
    shift_vec = (3, 5)
    sh_maps = []
    sh_rel = []
    with torch.no_grad():
        for v in sh_vars:
            m = seed42_models[v]
            y_orig = m(x_one)
            y_sh_in = m(torch.roll(x_one, shift_vec, dims=(-2, -1)))
            y_sh_out = torch.roll(y_orig, shift_vec, dims=(-2, -1))
            diff = (y_sh_in - y_sh_out).cpu().numpy()[0]
            base_norm = float(np.linalg.norm(y_sh_out.cpu().numpy()[0]))
            rel_pct = float(np.linalg.norm(diff) / max(base_norm, 1e-12) * 100.0)
            sh_maps.append(np.sqrt(np.mean(np.abs(diff) ** 2, axis=0)))
            sh_rel.append(rel_pct)

    sh_vmax = max(float(np.percentile(sh_maps[0], 99)), 1e-3)
    fig, axes = plt.subplots(1, len(sh_vars), figsize=(2.6 * len(sh_vars), 3.0), dpi=220)
    for j, v in enumerate(sh_vars):
        im = axes[j].imshow(sh_maps[j], cmap="magma", vmin=0.0, vmax=sh_vmax)
        lbl_pct = "0.000%" if sh_rel[j] < 1e-4 else f"{sh_rel[j]:.2f}%"
        axes[j].set_title(f"{DISPLAY_NAMES[v]}\nRel. Err: {lbl_pct}", fontsize=9, fontweight="bold")
        axes[j].axis("off")
    fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02, label="$\\|f(T_{3,5}x) - T_{3,5}f(x)\\|$")
    fig.suptitle("Visual Proof of Circular Shift Equivariance (Odd Shift $\\Delta=(+3,+5)$ on Real PolSAR Patch)", fontsize=11, fontweight="bold", y=1.03)
    plt.savefig(plot_dir / "fig6_shift_equivariance_visual.png", dpi=220, bbox_inches="tight")
    plt.close()

    # --- FIG 7: AI31203 Signal-Processing Deep Dive (ModReLU vs SplitReLU & 2D-FFT Aliasing) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), dpi=240)
    # Panel A: Activation & Post-LPF comparison
    sp_vars = ["d2", "d2_splitrelu", "d2_postlpf", "lpf"]
    sp_lbls = ["D2\n(modReLU)", "D2\n(Split-ReLU)", "D2\n(+Post-LPF)", "LPF\n(BlurPool)"]
    sp_cols = ["#16A085", "#E67E22", "#D35400", "#C0392B"]
    xp = np.arange(len(sp_vars))
    axes[0].bar(xp - 0.18, [by_v[v]["test_mse_mean"] for v in sp_vars],
                yerr=[by_v[v]["test_mse_std"] for v in sp_vars], width=0.35, color=sp_cols, capsize=3, edgecolor="black", lw=0.5, label="Test MSE")
    axes[0].set_xticks(xp); axes[0].set_xticklabels(sp_lbls)
    axes[0].set_ylabel("Complex Test MSE (↓)")
    axes[0].set_title("A. Activation & Post-LPF Ablation")
    for idx, v in enumerate(sp_vars):
        axes[0].text(idx - 0.18, by_v[v]["test_mse_mean"] + by_v[v]["test_mse_std"] + 0.002,
                     f"{by_v[v]['test_mse_mean']:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax0b = axes[0].twinx()
    ax0b.spines["top"].set_visible(False)
    ax0b.plot(xp + 0.18, [by_v[v]["phase_mae_deg_mean"] for v in sp_vars], "ko--", lw=1.8, ms=6, label="Phase MAE (°)")
    ax0b.set_ylabel("Off-Diag Phase MAE (°) (↓)")

    # Panel B: 2D-FFT Radial Spatial Frequency Power Spectrum (Nyquist Analysis)
    rad_cfg = [
        ("ground_truth", "Ground Truth PolSAR", "#000000", "-", 2.4),
        ("d1", "LPS PolyDec D1 (No Post-LPF)", "#16A085", "-", 2.0),
        ("d2", "LPS PolyDec D2 (No Post-LPF)", "#2980B9", "--", 1.8),
        ("d2_postlpf", "D2 + Post-LPF (Attenuates HF!)", "#D35400", "-.", 2.0),
        ("lpf", "BlurPool LPF (Attenuates HF!)", "#C0392B", ":", 2.0),
    ]
    for key, lbl, col, ls, lw in rad_cfg:
        if key in spec_profiles:
            axes[1].plot(freqs, spec_profiles[key][1], label=lbl, color=col, ls=ls, lw=lw)
    axes[1].axvline(0.5, color="gray", ls="--", lw=1.0, alpha=0.7)
    axes[1].text(0.52, axes[1].get_ylim()[0] + 0.15, "Half-Nyquist\n($\\omega=\\pi/2$)", fontsize=8, color="gray")
    axes[1].set_xlabel("Normalized Radial Spatial Frequency ($\\omega / \\pi$)")
    axes[1].set_ylabel("Mean 2D-FFT Log Power $\\log_{10}(1+|X(\\omega)|^2)$")
    axes[1].set_title("B. 2D-FFT Radial Power Spectrum (All 320 Test Patches)")
    axes[1].legend(fontsize=7.8, loc="upper right", framealpha=0.92)

    # Panel C: 2D-FFT Spectral Difference |log S(D2+PostLPF) - log S(GT)| vs |log S(D2) - log S(GT)|
    diff_nolpf = spec_profiles["d2"][0] - gt_log2d
    diff_lpf = spec_profiles["d2_postlpf"][0] - gt_log2d
    combined = np.concatenate([diff_nolpf, np.full((32, 2), np.nan), diff_lpf], axis=1)
    lim = float(np.nanpercentile(np.abs(combined), 99))
    im_s = axes[2].imshow(combined, cmap="RdBu_r", vmin=-lim, vmax=lim)
    axes[2].set_title("C. 2D-FFT Error: D2 (Left) vs D2+PostLPF (Right)")
    axes[2].set_xticks([16, 50]); axes[2].set_xticklabels(["D2 (No LPF)", "D2 (+Post-LPF)"])
    axes[2].set_yticks([])
    fig.colorbar(im_s, ax=axes[2], fraction=0.046, pad=0.04, label="$\\Delta \\log_{10}$ Power")
    plt.tight_layout()
    plt.savefig(plot_dir / "fig7_signal_processing_ablations.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 8: Polynomial Order Probing (Logit Contributions & Masking Delta-MSE) ---
    poly_vars = [v for v in ["d1", "d2", "d3", "d4", "d6"] if v in by_v]
    if contrib_rows and imp_rows:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5), dpi=240)
        # Panel A: Phase-centered logit contribution per order for D4 & D6 (Stage 1 vs Stage 2)
        focus_v = "d6" if "d6" in poly_vars else poly_vars[-1]
        orders_f = sorted({r["order"] for r in contrib_rows if r["variant"] == focus_v})
        s1_vals = [np.mean([r["phase_centered_abs"] for r in contrib_rows if r["variant"] == focus_v and r["stage"] == "stage1" and r["order"] == o]) for o in orders_f]
        s2_vals = [np.mean([r["phase_centered_abs"] for r in contrib_rows if r["variant"] == focus_v and r["stage"] == "stage2" and r["order"] == o]) for o in orders_f]
        xo = np.arange(len(orders_f))
        axes[0].bar(xo - 0.18, s1_vals, width=0.35, color="#16A085", label="Stage 1 Selector (32→16)", edgecolor="black", lw=0.5)
        axes[0].bar(xo + 0.18, s2_vals, width=0.35, color="#2980B9", label="Stage 2 Selector (16→8)", edgecolor="black", lw=0.5)
        axes[0].set_xticks(xo); axes[0].set_xticklabels([f"Order {o}" for o in orders_f])
        axes[0].set_yscale("log")
        axes[0].set_ylabel("Mean Phase-Centered Contribution (log scale)")
        axes[0].set_title(f"A. Per-Order Logit Influence ({DISPLAY_NAMES[focus_v]}, 3-Seed Mean)")
        axes[0].legend()

        # Panel B: Inference-only order removal Delta MSE across D1..D6
        max_ord = max(int(v[1:]) for v in poly_vars)
        width = 0.78 / len(poly_vars)
        p_cols = ["#16A085", "#2980B9", "#8E44AD", "#D35400", "#2C3E50"]
        for k, v in enumerate(poly_vars):
            ords = list(range(1, int(v[1:]) + 1))
            dm = [np.mean([r["delta_mse"] for r in imp_rows if r["variant"] == v and r["intervention"] == "remove_order" and r["removed_orders"] == str(o)]) for o in ords]
            ds = [np.std([r["delta_mse"] for r in imp_rows if r["variant"] == v and r["intervention"] == "remove_order" and r["removed_orders"] == str(o)], ddof=1) for o in ords]
            axes[1].bar([o - 0.39 + width * (k + 0.5) for o in ords], dm, yerr=ds, width=width, capsize=2.5,
                        color=p_cols[k % len(p_cols)], label=v.upper(), edgecolor="black", lw=0.4)
        axes[1].axhline(0, color="black", lw=0.8)
        axes[1].set_xticks(range(1, max_ord + 1))
        axes[1].set_xlabel("Zeroed Polynomial Order (Inference-Only Intervention)")
        axes[1].set_ylabel("$\\Delta$ Test MSE (Masked $-$ Intact)")
        axes[1].set_title("B. Causal Reconstruction Impact of Removing Orders")
        axes[1].legend(ncol=len(poly_vars), loc="upper right", fontsize=8)
        plt.tight_layout()
        plt.savefig(plot_dir / "fig8_order_importance.png", dpi=240, bbox_inches="tight")
        plt.close()

    print(f"\nSaved all CSVs and 9 publication-grade plots in: {res_dir}")


if __name__ == "__main__":
    main()

