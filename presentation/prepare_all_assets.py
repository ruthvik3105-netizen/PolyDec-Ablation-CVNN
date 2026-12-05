import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Render all LaTeX equations, vector diagrams, and polished figures for the 18-slide deck."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import torch

from src.polsar_data import get_polsar_splits, decompress_t3
from src.polsar_models import build_benchmark_model

RES_DIR = Path("results/polsar_sf/polsar_sf_60ep")
PLOT_DIR = RES_DIR / "plots"
ASSET_DIR = Path("presentation/assets")
ASSET_DIR.mkdir(parents=True, exist_ok=True)

DISPLAY_NAMES = {
    "strided": "CVNN Strided", "lpf": "CVNN LPF", "dual_rvnn": "Dual-RVNN (LPS)",
    "aps": "CVNN APS", "norm": "LPS Norm", "d1": "LPS PolyDec D1", "d2": "LPS PolyDec D2",
    "d3": "LPS PolyDec D3", "d4": "LPS PolyDec D4", "d6": "LPS PolyDec D6",
    "mlp": "LPS MLP", "d2_splitrelu": "D2 (Split-ReLU)", "d2_postlpf": "D2 (+Post-LPF)",
    "cheby_d2": "ChebyPolyDec D2", "cheby_d3": "ChebyPolyDec D3",
    "cheby_d4": "ChebyPolyDec D4", "cheby_d6": "ChebyPolyDec D6",
}
SHORT_NAMES = {
    "strided": "Strided", "lpf": "LPF", "dual_rvnn": "Dual-\nRVNN", "aps": "APS",
    "norm": "Norm", "d1": "D1", "d2": "D2", "d3": "D3", "d4": "D4", "d6": "D6",
    "mlp": "MLP", "cheby_d3": "Cheby\nD3",
}


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 10, "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8, "legend.fontsize": 8.3,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    })


def _bar_color(v):
    if v in ("strided", "lpf"): return "#C0392B"
    if v == "dual_rvnn": return "#7F8C8D"
    if v in ("aps", "norm"): return "#2980B9"
    if v in ("d1", "d2", "d3", "d4", "d6"): return "#16A085"
    if v == "mlp": return "#8E44AD"
    if v.startswith("cheby_"): return "#0B5345"
    return "#D35400"


def polish_csv_plots():
    set_style()
    summary = {r["variant"]: {k: float(v) if k not in ("variant", "label") else v for k, v in r.items()}
               for r in csv.DictReader(open(RES_DIR / "summary.csv"))}

    # --- FIG 1 (includes Cheby D3 highlight!) ---
    core = ["strided", "lpf", "dual_rvnn", "aps", "norm", "d1", "d2", "d3", "d4", "d6", "cheby_d3", "mlp"]
    xp = np.arange(len(core))
    cols = [_bar_color(v) for v in core]
    lbls = [SHORT_NAMES[v] for v in core]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.55), dpi=240)

    vals = [summary[v]["test_mse_mean"] for v in core]
    errs = [summary[v]["test_mse_std"] for v in core]
    axes[0].bar(xp, vals, yerr=errs, color=cols, capsize=3, alpha=0.92, edgecolor="black", lw=0.5)
    axes[0].set_xticks(xp); axes[0].set_xticklabels(lbls, rotation=25, ha="right")
    axes[0].set_ylabel("Complex Test MSE (↓)"); axes[0].set_title("A. Complex Reconstruction MSE")

    vals = [summary[v]["h_alpha_oa_mean"] for v in core]
    errs = [summary[v]["h_alpha_oa_std"] for v in core]
    axes[1].bar(xp, vals, yerr=errs, color=cols, capsize=3, alpha=0.92, edgecolor="black", lw=0.5)
    axes[1].set_xticks(xp); axes[1].set_xticklabels(lbls, rotation=25, ha="right")
    axes[1].set_ylabel("Cloude-Pottier $H-\\alpha$ OA (%) (↑)")
    axes[1].set_ylim(60, 74.5); axes[1].set_title("B. Polarimetric $H-\\alpha$ Preservation")

    vals = [summary[v]["shift_err_mean_pct_mean"] for v in core]
    axes[2].bar(xp, vals, color=cols, alpha=0.92, edgecolor="black", lw=0.5)
    axes[2].set_xticks(xp); axes[2].set_xticklabels(lbls, rotation=25, ha="right")
    axes[2].set_ylabel("Mean Circular Shift Error Cr. S. (%) (↓)")
    axes[2].set_ylim(0, max(vals) * 1.15)
    axes[2].set_title("C. Shift Equivariance Verification")
    for idx, (v, val) in enumerate(zip(core, vals)):
        txt = "0.01%*" if v == "aps" else ("0.00%" if val < 1e-3 else f"{val:.1f}%")
        axes[2].text(idx, val + max(vals) * 0.03, txt, ha="center", va="bottom", fontsize=7.3, fontweight="bold", rotation=90 if val < 1.0 else 0)
    axes[2].text(0.98, 0.88, "*APS: 1 near-tie flip\n(max 12.75% in s42)", transform=axes[2].transAxes,
                 ha="right", va="top", fontsize=7.7, color="#1F4E79",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#EBF5FB", ec="#2980B9", lw=0.7))

    legend_elems = [
        Patch(facecolor="#C0392B", label="Non-Equiv. CVNN"),
        Patch(facecolor="#7F8C8D", label="Dual-RVNN (LPS)"),
        Patch(facecolor="#2980B9", label="APS / LPS Norm"),
        Patch(facecolor="#16A085", label="Raw PolyDec (D1–D6)"),
        Patch(facecolor="#0B5345", label="ChebyPolyDec (Ours)"),
        Patch(facecolor="#8E44AD", label="LPS MLP"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.03), frameon=False, fontsize=8.6)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOT_DIR / "fig1_benchmark_comparison.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 4 (REAL Noise Robustness — now includes ChebyPolyDec D3!) ---
    noise_summary = list(csv.DictReader(open(RES_DIR / "noise_summary.csv")))
    snr_labels = ["clean", "30", "20", "10", "0"]
    n_plot_vars = ["dual_rvnn", "lpf", "strided", "aps", "norm", "d1", "d3", "cheby_d3", "mlp"]
    n_styles = {
        "dual_rvnn": ("#7F8C8D", "s", "--"), "lpf": ("#C0392B", "^", ":"),
        "strided": ("#E74C3C", "v", "-."), "aps": ("#3498DB", "D", "--"),
        "norm": ("#1F618D", "o", "-"), "d1": ("#16A085", "o", "-"),
        "d3": ("#F39C12", "^", "-."), "cheby_d3": ("#0B5345", "P", "-"),
        "mlp": ("#8E44AD", "*", "--"),
    }
    x_snr = np.arange(len(snr_labels))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.75), dpi=240)
    for v in n_plot_vars:
        c, mk, ls = n_styles[v]
        rows = [next(r for r in noise_summary if r["variant"] == v and r["snr_db"] == sl) for sl in snr_labels]
        m_mse = np.array([float(r["mse_mean"]) for r in rows])
        s_mse = np.array([float(r["mse_std"]) for r in rows])
        m_oa = np.array([float(r["h_alpha_oa_mean"]) for r in rows])
        s_oa = np.array([float(r["h_alpha_oa_std"]) for r in rows])
        lw = 2.4 if v == "cheby_d3" else 1.8
        axes[0].plot(x_snr, m_mse, marker=mk, ls=ls, color=c, lw=lw, ms=5.5, label=DISPLAY_NAMES[v])
        axes[0].fill_between(x_snr, np.maximum(m_mse - s_mse, 1e-4), m_mse + s_mse, color=c, alpha=0.09)
        axes[1].plot(x_snr, m_oa, marker=mk, ls=ls, color=c, lw=lw, ms=5.5, label=DISPLAY_NAMES[v])
        axes[1].fill_between(x_snr, m_oa - s_oa, m_oa + s_oa, color=c, alpha=0.09)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x_snr); axes[0].set_xticklabels(["Clean", "30 dB", "20 dB", "10 dB", "0 dB"])
    axes[0].set_xlabel("Input Complex AWGN SNR"); axes[0].set_ylabel("Test Complex MSE vs Clean Target (log)")
    axes[0].set_title("A. Reconstruction MSE Under Complex AWGN (Measured)")
    axes[1].set_xticks(x_snr); axes[1].set_xticklabels(["Clean", "30 dB", "20 dB", "10 dB", "0 dB"])
    axes[1].set_xlabel("Input Complex AWGN SNR"); axes[1].set_ylabel("Cloude-Pottier $H-\\alpha$ OA (%)")
    axes[1].set_title("B. Polarimetric $H-\\alpha$ Resilience Under Noise (Measured)")
    axes[1].legend(loc="lower left", ncol=2, fontsize=7.8, framealpha=0.93)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "fig4_noise_robustness_real.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 8 (clean headroom above D3 error bar) ---
    contrib_rows = list(csv.DictReader(open(RES_DIR / "order_contributions.csv")))
    imp_rows = list(csv.DictReader(open(RES_DIR / "order_importance.csv")))
    poly_vars = ["d1", "d2", "d3", "d4", "d6"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5), dpi=240)
    orders_f = list(range(1, 7))
    s1 = [np.mean([float(r["phase_centered_abs"]) for r in contrib_rows if r["variant"] == "d6" and r["stage"] == "stage1" and int(r["order"]) == o]) for o in orders_f]
    s2 = [np.mean([float(r["phase_centered_abs"]) for r in contrib_rows if r["variant"] == "d6" and r["stage"] == "stage2" and int(r["order"]) == o]) for o in orders_f]
    xo = np.arange(len(orders_f))
    axes[0].bar(xo - 0.18, s1, width=0.35, color="#16A085", label="Stage 1 Selector (32→16)", edgecolor="black", lw=0.5)
    axes[0].bar(xo + 0.18, s2, width=0.35, color="#2980B9", label="Stage 2 Selector (16→8)", edgecolor="black", lw=0.5)
    axes[0].set_yscale("log"); axes[0].set_ylim(2e-4, 1.5e7)
    axes[0].set_xticks(xo); axes[0].set_xticklabels([f"Order {o}" for o in orders_f])
    axes[0].set_ylabel("Mean Phase-Centered Contribution (log)")
    axes[0].set_title("A. Exponential Monomial Explosion (Raw PolyDec D6)")
    axes[0].legend(loc="upper left", framealpha=0.92)

    width = 0.78 / len(poly_vars)
    p_cols = ["#16A085", "#2980B9", "#8E44AD", "#D35400", "#2C3E50"]
    y_hi = 0.0
    for k, v in enumerate(poly_vars):
        ords = list(range(1, int(v[1:]) + 1))
        dm = [np.mean([float(r["delta_mse"]) for r in imp_rows if r["variant"] == v and r["intervention"] == "remove_order" and r["removed_orders"] == str(o)]) for o in ords]
        ds = [np.std([float(r["delta_mse"]) for r in imp_rows if r["variant"] == v and r["intervention"] == "remove_order" and r["removed_orders"] == str(o)], ddof=1) for o in ords]
        y_hi = max(y_hi, max(m + s for m, s in zip(dm, ds)))
        axes[1].bar([o - 0.39 + width * (k + 0.5) for o in ords], dm, yerr=ds, width=width, capsize=2.5,
                    color=p_cols[k], label=v.upper(), edgecolor="black", lw=0.4)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_ylim(-1.6e-4, y_hi * 1.24)
    axes[1].set_xticks(range(1, 7))
    axes[1].set_xlabel("Zeroed Polynomial Order (Inference-Only Intervention)")
    axes[1].set_ylabel("$\\Delta$ Test MSE (Masked $-$ Intact)")
    axes[1].set_title("B. Causal Reconstruction Impact of Removing Orders")
    axes[1].legend(ncol=5, loc="upper right", fontsize=8, framealpha=0.94)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "fig8_order_importance.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 9 (Polished non-overlapping annotation in Panel C) ---
    degs = [2, 3, 4, 6]
    xd = np.arange(len(degs))
    raw_vs = [f"d{d}" for d in degs]; chb_vs = [f"cheby_d{d}" for d in degs]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.45), dpi=240)

    rm = [summary[v]["test_mse_mean"] for v in raw_vs]; rs = [summary[v]["test_mse_std"] for v in raw_vs]
    cm = [summary[v]["test_mse_mean"] for v in chb_vs]; cs = [summary[v]["test_mse_std"] for v in chb_vs]
    axes[0].bar(xd - 0.19, rm, yerr=rs, width=0.36, color="#D97724", capsize=3, edgecolor="black", lw=0.5, label="Raw PolyDec (Gabot et al.)")
    axes[0].bar(xd + 0.19, cm, yerr=cs, width=0.36, color="#0E7C7B", capsize=3, edgecolor="black", lw=0.5, label="ChebyPolyDec (Ours, 0 extra params)")
    axes[0].axhline(summary["norm"]["test_mse_mean"], color="#2980B9", ls="--", lw=1.4, label=f"LPS Norm ({summary['norm']['test_mse_mean']:.4f})")
    axes[0].axhline(summary["mlp"]["test_mse_mean"], color="#8E44AD", ls=":", lw=1.6, label=f"LPS MLP ({summary['mlp']['test_mse_mean']:.4f})")
    axes[0].set_xticks(xd); axes[0].set_xticklabels([f"D{d}\n(+{int(summary[f'd{d}']['proj_params'])})" for d in degs])
    axes[0].set_ylim(0.050, 0.0745); axes[0].set_ylabel("Complex Test MSE (↓)")
    axes[0].set_title("A. Complex MSE: 12/12 Paired Wins")
    for i in range(len(degs)):
        pct = (cm[i] - rm[i]) / rm[i] * 100.0
        axes[0].text(xd[i] + 0.19, cm[i] + cs[i] + 0.0007, f"{pct:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0E7C7B")
    axes[0].legend(loc="upper right", fontsize=7.6, framealpha=0.94)

    rp = [summary[v]["phase_mae_deg_mean"] for v in raw_vs]; rps = [summary[v]["phase_mae_deg_std"] for v in raw_vs]
    cp = [summary[v]["phase_mae_deg_mean"] for v in chb_vs]; cps = [summary[v]["phase_mae_deg_std"] for v in chb_vs]
    axes[1].bar(xd - 0.19, rp, yerr=rps, width=0.36, color="#D97724", capsize=3, edgecolor="black", lw=0.5, label="Raw PolyDec")
    axes[1].bar(xd + 0.19, cp, yerr=cps, width=0.36, color="#0E7C7B", capsize=3, edgecolor="black", lw=0.5, label="ChebyPolyDec (Ours)")
    axes[1].axhline(summary["mlp"]["phase_mae_deg_mean"], color="#8E44AD", ls=":", lw=1.6, label=f"LPS MLP ({summary['mlp']['phase_mae_deg_mean']:.2f}°)")
    axes[1].set_xticks(xd); axes[1].set_xticklabels([f"D{d}" for d in degs])
    axes[1].set_ylim(26.5, 33.4); axes[1].set_ylabel("Off-Diagonal Phase MAE (°) (↓)")
    axes[1].set_title("B. Complex Phase Fidelity Restored")
    for i in range(len(degs)):
        axes[1].text(xd[i] + 0.19, cp[i] + cps[i] + 0.16, f"{cp[i] - rp[i]:+.1f}°", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0E7C7B")
    axes[1].legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    ords = list(range(1, 7))
    raw_s2 = [np.mean([float(r["phase_centered_abs"]) for r in contrib_rows if r["variant"] == "d6" and r["stage"] == "stage2" and int(r["order"]) == o]) for o in ords]
    chb_s2 = [np.mean([float(r["phase_centered_abs"]) for r in contrib_rows if r["variant"] == "cheby_d6" and r["stage"] == "stage2" and int(r["order"]) == o]) for o in ords]
    xo = np.arange(len(ords))
    axes[2].bar(xo - 0.19, raw_s2, width=0.36, color="#C0392B", edgecolor="black", lw=0.5, label="Raw PolyDec D6 (Explodes!)")
    axes[2].bar(xo + 0.19, chb_s2, width=0.36, color="#0E7C7B", edgecolor="black", lw=0.5, label="ChebyPolyDec D6 (Bounded!)")
    axes[2].set_yscale("log"); axes[2].set_ylim(1e-3, 4e7)
    axes[2].set_xticks(xo); axes[2].set_xticklabels([f"O{o}" for o in ords])
    axes[2].set_ylabel("Stage-2 Phase-Centered Contribution (log)")
    axes[2].set_title("C. Monomial Explosion Completely Cured")
    axes[2].legend(loc="upper left", fontsize=7.6, framealpha=0.94)
    axes[2].annotate("1.90×10⁶\n(Exploded!)", xy=(5 - 0.19, raw_s2[-1]), xytext=(2.8, 3.8e6),
                     arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.3),
                     fontsize=7.7, fontweight="bold", color="#C0392B",
                     bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#C0392B", lw=0.7))
    axes[2].annotate("0.186\n(10⁷× smaller!)", xy=(5 + 0.19, chb_s2[-1]), xytext=(0.45, 5e2),
                     arrowprops=dict(arrowstyle="->", color="#0E7C7B", lw=1.3, connectionstyle="arc3,rad=0.18"),
                     fontsize=7.7, fontweight="bold", color="#0E7C7B",
                     bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec="#0E7C7B", lw=0.7))
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "fig9_cheby_vs_polydec.png", dpi=240, bbox_inches="tight")
    plt.close()


def polish_fig6_and_fig7():
    set_style()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, test_x, meta = get_polsar_splits()
    test_np = test_x.numpy()
    test_phys = decompress_t3(test_np, scale=meta["scale"], rms=meta["rms"])
    pauli_var = np.var(test_phys[:, :3].real, axis=(2, 3)).sum(axis=1)
    best_patch_idx = int(np.argsort(pauli_var)[int(0.88 * len(pauli_var))])

    def load_s42(v):
        ck = torch.load(Path("checkpoints/polsar_sf/polsar_sf_60ep") / f"{v}_seed42.pt", map_location="cpu", weights_only=True)
        m = build_benchmark_model(v, in_channels=ck["cfg"]["channels"], base_channels=ck["cfg"]["base_channels"])
        m.load_state_dict(ck["state"])
        return m.to(device).eval()

    sh_vars = ["strided", "lpf", "aps", "d1", "cheby_d3"]
    x_one = test_x[best_patch_idx:best_patch_idx + 1].to(device)
    sh_maps, sh_rel = [], []
    with torch.no_grad():
        for v in sh_vars:
            m = load_s42(v)
            y0 = m(x_one)
            y_in = m(torch.roll(x_one, (3, 5), dims=(-2, -1)))
            y_out = torch.roll(y0, (3, 5), dims=(-2, -1))
            diff = (y_in - y_out).cpu().numpy()[0]
            rel = float(np.linalg.norm(diff) / max(float(np.linalg.norm(y_out.cpu().numpy()[0])), 1e-12) * 100.0)
            sh_maps.append(np.sqrt(np.mean(np.abs(diff) ** 2, axis=0)))
            sh_rel.append(rel)

    sh_vmax = max(float(np.percentile(sh_maps[0], 99)), 1e-3)
    fig, axes = plt.subplots(1, len(sh_vars), figsize=(2.6 * len(sh_vars), 2.95), dpi=240)
    for j, v in enumerate(sh_vars):
        im = axes[j].imshow(sh_maps[j], cmap="magma", vmin=0.0, vmax=sh_vmax)
        lbl = "0.00%" if sh_rel[j] < 0.01 else f"{sh_rel[j]:.2f}%"
        axes[j].set_title(f"{DISPLAY_NAMES[v]}\nRel. Err: {lbl}", fontsize=9, fontweight="bold")
        axes[j].axis("off")
    fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.02, label="$\\|f(T_{3,5}x) - T_{3,5}f(x)\\|$")
    fig.suptitle("Visual Proof of Circular Shift Equivariance (Odd Shift $\\Delta=(+3,+5)$ on Real PolSAR Patch)", fontsize=11, fontweight="bold", y=1.03)
    plt.savefig(PLOT_DIR / "fig6_shift_equivariance_visual.png", dpi=240, bbox_inches="tight")
    plt.close()

    summary = {r["variant"]: {k: float(v) if k not in ("variant", "label") else v for k, v in r.items()}
               for r in csv.DictReader(open(RES_DIR / "summary.csv"))}

    def radial_fft(arr):
        spec = np.fft.fftshift(np.fft.fft2(arr, axes=(-2, -1)), axes=(-2, -1))
        p2d = np.mean(np.abs(spec) ** 2, axis=(0, 1))
        h, w = p2d.shape
        yy, xx = np.ogrid[:h, :w]
        rr = np.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2)
        max_r = min(h // 2, w // 2)
        rad = np.array([float(np.log10(1.0 + p2d[(rr >= r) & (rr < r + 1)].mean())) for r in range(max_r)])
        return np.log10(1.0 + p2d), (np.arange(max_r) + 0.5) / float(max_r), rad

    @torch.no_grad()
    def pred_v(v):
        m = load_s42(v)
        return torch.cat([m(test_x[i:i + 64].to(device)).cpu() for i in range(0, len(test_x), 64)], dim=0).numpy()

    gt_l2d, freqs, gt_rad = radial_fft(test_np)
    profs = {"ground_truth": (gt_l2d, gt_rad)}
    for v in ["d1", "d2", "d2_postlpf", "lpf"]:
        l2d, _, rad = radial_fft(pred_v(v))
        profs[v] = (l2d, rad)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4), dpi=240)
    sp_vars = ["d2", "d2_splitrelu", "d2_postlpf", "lpf"]
    sp_lbls = ["D2\n(modReLU)", "D2\n(Split-ReLU)", "D2\n(+Post-LPF)", "LPF\n(BlurPool)"]
    sp_cols = ["#16A085", "#E67E22", "#D35400", "#C0392B"]
    xp = np.arange(len(sp_vars))
    axes[0].bar(xp - 0.18, [summary[v]["test_mse_mean"] for v in sp_vars],
                yerr=[summary[v]["test_mse_std"] for v in sp_vars], width=0.36, color=sp_cols,
                capsize=3, edgecolor="black", lw=0.5)
    axes[0].set_xticks(xp); axes[0].set_xticklabels(sp_lbls)
    axes[0].set_ylim(0, 0.132); axes[0].set_ylabel("Complex Test MSE (↓)")
    axes[0].set_title("A. Activation & Post-LPF Ablation")
    for idx, v in enumerate(sp_vars):
        axes[0].text(idx - 0.18, summary[v]["test_mse_mean"] + summary[v]["test_mse_std"] + 0.0025,
                     f"{summary[v]['test_mse_mean']:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax0b = axes[0].twinx(); ax0b.spines["top"].set_visible(False)
    l_ph, = ax0b.plot(xp + 0.18, [summary[v]["phase_mae_deg_mean"] for v in sp_vars], "ko--", lw=1.8, ms=6)
    ax0b.set_ylabel("Off-Diag Phase MAE (°) (↓)"); ax0b.set_ylim(27, 46)
    axes[0].legend([Patch(facecolor="#16A085", edgecolor="black", lw=0.5), l_ph],
                   ["Test MSE (↓)", "Phase MAE (°) (↓)"], loc="upper left", fontsize=7.8, framealpha=0.92)

    for key, lbl, col, ls, lw in [
        ("ground_truth", "Ground Truth PolSAR", "#000000", "-", 2.4),
        ("d1", "LPS PolyDec D1 (No LPF)", "#16A085", "-", 2.0),
        ("d2", "LPS PolyDec D2 (No LPF)", "#2980B9", "--", 1.8),
        ("d2_postlpf", "D2 + Post-LPF (HF Notch!)", "#D35400", "-.", 2.0),
        ("lpf", "BlurPool LPF (HF Cutoff!)", "#C0392B", ":", 2.0),
    ]:
        axes[1].plot(freqs, profs[key][1], label=lbl, color=col, ls=ls, lw=lw)
    axes[1].axvline(0.5, color="#555555", ls="--", lw=1.0, alpha=0.75)
    axes[1].text(0.47, 4.35, "Half-Nyquist\n($\\omega=\\pi/2$)", ha="right", va="top", fontsize=8, color="#444444")
    axes[1].set_xlabel("Normalized Radial Spatial Frequency ($\\omega / \\pi$)")
    axes[1].set_ylabel("Mean 2D-FFT Log Power $\\log_{10}(1+|X(\\omega)|^2)$")
    axes[1].set_title("B. 2D-FFT Radial Power Spectrum")
    axes[1].legend(fontsize=7.7, loc="upper right", framealpha=0.92)

    diff_nolpf = profs["d2"][0] - gt_l2d; diff_lpf = profs["d2_postlpf"][0] - gt_l2d
    combined = np.concatenate([diff_nolpf, np.full((32, 2), np.nan), diff_lpf], axis=1)
    lim = float(np.nanpercentile(np.abs(combined), 99))
    im_s = axes[2].imshow(combined, cmap="RdBu_r", vmin=-lim, vmax=lim)
    axes[2].set_title("C. 2D-FFT Error: No LPF vs +Post-LPF", fontsize=10.5)
    axes[2].set_xticks([16, 50]); axes[2].set_xticklabels(["D2 (No LPF)", "D2 (+Post-LPF)"])
    axes[2].set_yticks([])
    fig.colorbar(im_s, ax=axes[2], fraction=0.046, pad=0.04, label="$\\Delta \\log_{10}$ Power")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "fig7_signal_processing_ablations.png", dpi=240, bbox_inches="tight")
    plt.close()


def render_math_equations():
    eqs = {
        "eq_modrelu.png": (r"$\mathrm{modReLU}(z) = \mathrm{ReLU}(|z| + b)\,\frac{z}{|z|+\varepsilon} \quad (\mathrm{exact\ phase\ preservation})$", 13.5, "#0F294A", 8.0),
        "eq_splitrelu.png": (r"$\mathrm{SplitReLU}(z) = \mathrm{ReLU}(\Re(z)) + j\,\mathrm{ReLU}(\Im(z)) \quad (\mathrm{collapses\ }\theta \to [0,\frac{\pi}{2}])$", 13.0, "#9A3412", 8.0),
        "eq_wirtinger.png": (r"$\frac{\partial L}{\partial z^*} = \frac{1}{2}\left(\frac{\partial L}{\partial a} + j\,\frac{\partial L}{\partial b}\right), \quad z = a + jb \in \mathbb{C}, \; L:\mathbb{C}^N \to \mathbb{R}$", 13.0, "#1E3A5F", 8.0),
        "eq_polydec.png": (r"$\mathrm{PolyDec}_l(\mathbf{z}) = \beta + \sum_{m=1}^{M}\sum_{i=0}^{m} \theta_{m,i}\, a_l^{\,i}\, b_l^{\,m-i}, \quad a_l=\Re(z_l),\; b_l=\Im(z_l)$", 14.0, "#0F294A", 8.0),
        "eq_mlp.png": (r"$\mathrm{MLP}_l(\mathbf{z}) = W_2\,\mathrm{ReLU}\!\left(W_1 [\Re(z_l),\;\Im(z_l)]^T + \mathbf{b}_1\right) + b_2$", 13.5, "#4A1D6B", 8.0),
        "eq_compress.png": (r"$\mathcal{C}(z) = \log\!\left(1 + \frac{|z|}{s}\right)e^{j\arg(z)} \;\Longleftrightarrow\; \mathcal{C}^{-1}(w) = s\left(e^{|w|}-1\right)e^{j\arg(w)}$", 13.5, "#0F294A", 8.0),
        "eq_cheby.png": (r"$\tilde{z}_l = \frac{\tanh(|z_l|)}{|z_l|+\varepsilon}\,z_l = \tilde{a}_l + j\tilde{b}_l \in \mathbb{D}, \qquad \mathrm{ChebyPolyDec}_l(\mathbf{z}) = \beta + \sum_{m=1}^{M}\sum_{i=0}^{m}\theta_{m,i}\,T_i(\tilde{a}_l)\,T_{m-i}(\tilde{b}_l)$", 13.5, "#0F294A", 11.5),
    }
    for fname, (tex, fsz, col, fw) in eqs.items():
        fig = plt.figure(figsize=(fw, 0.76), dpi=300)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        ax.text(0.5, 0.5, tex, fontsize=fsz, color=col, ha="center", va="center")
        plt.savefig(ASSET_DIR / fname, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
        plt.close()


def render_diagrams():
    # Diagram 1: 2D Polyphase Permutation
    fig, ax = plt.subplots(figsize=(7.2, 4.7), dpi=260)
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.5); ax.axis("off")
    colors = {(0, 0): "#2E6DB4", (0, 1): "#D97724", (1, 0): "#2B8A67", (1, 1): "#7D4EAB"}

    def draw_grid(x0, y0, cell, mat, title):
        ax.text(x0 + 2 * cell, y0 + 4 * cell + 0.18, title, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F294A")
        for r in range(4):
            for c in range(4):
                pr, pc = mat[r][c]
                rect = FancyBboxPatch((x0 + c * cell, y0 + (3 - r) * cell), cell * 0.92, cell * 0.92,
                                      boxstyle="round,pad=0.02", fc=colors[(pr % 2, pc % 2)], ec="white", lw=1.0)
                ax.add_patch(rect)
                ax.text(x0 + (c + 0.46) * cell, y0 + (3 - r + 0.46) * cell, f"{pr},{pc}",
                        ha="center", va="center", color="white", fontsize=6.8, fontweight="bold")

    def draw_sub(x0, y0, cell, sub_mat, title, sub_lbl=""):
        ax.text(x0 + cell, y0 + 2 * cell + 0.14, title, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E293B")
        for r in range(2):
            for c in range(2):
                pr, pc = sub_mat[r][c]
                rect = FancyBboxPatch((x0 + c * cell, y0 + (1 - r) * cell), cell * 0.92, cell * 0.92,
                                      boxstyle="round,pad=0.02", fc=colors[(pr % 2, pc % 2)], ec="white", lw=1.0)
                ax.add_patch(rect)
                ax.text(x0 + (c + 0.46) * cell, y0 + (1 - r + 0.46) * cell, f"{pr},{pc}",
                        ha="center", va="center", color="white", fontsize=6.6, fontweight="bold")
        if sub_lbl:
            ax.text(x0 + cell, y0 - 0.18, sub_lbl, ha="center", va="top", fontsize=6.8, color="#334155")

    orig = [[(r, c) for c in range(4)] for r in range(4)]
    shft = [[(r, (c - 1) % 4) for c in range(4)] for r in range(4)]
    draw_grid(0.25, 4.05, 0.46, orig, "Original 4×4 Feature Map")
    draw_grid(0.25, 0.85, 0.46, shft, "Shifted Input T(x)  (Δx = +1)")
    ax.annotate("", xy=(1.17, 3.15), xytext=(1.17, 3.95), arrowprops=dict(arrowstyle="->", color="#C0392B", lw=2.0))
    ax.text(1.30, 3.55, "Circular\nShift (+1)", fontsize=7.4, color="#C0392B", fontweight="bold", va="center")

    xs = [3.1, 4.85, 6.6, 8.35]
    p_orig = [[[orig[0][0], orig[0][2]], [orig[2][0], orig[2][2]]], [[orig[0][1], orig[0][3]], [orig[2][1], orig[2][3]]],
              [[orig[1][0], orig[1][2]], [orig[3][0], orig[3][2]]], [[orig[1][1], orig[1][3]], [orig[3][1], orig[3][3]]]]
    p_shft = [[[shft[0][0], shft[0][2]], [shft[2][0], shft[2][2]]], [[shft[0][1], shft[0][3]], [shft[2][1], shft[2][3]]],
              [[shft[1][0], shft[1][2]], [shft[3][0], shft[3][2]]], [[shft[1][1], shft[1][3]], [shft[3][1], shft[3][3]]]]
    p_names = ["Poly(0,0)", "Poly(0,1)", "Poly(1,0)", "Poly(1,1)"]
    s_lbls = ["= T_coarse(Poly(0,1))", "= Poly(0,0)", "= T_coarse(Poly(1,1))", "= Poly(1,0)"]
    for i in range(4):
        draw_sub(xs[i], 4.5, 0.48, p_orig[i], p_names[i])
        draw_sub(xs[i], 1.3, 0.48, p_shft[i], f"Slot {p_names[i]}", s_lbls[i])
    for a, b, col in [(0, 1, "#2E6DB4"), (1, 0, "#D97724"), (2, 3, "#2B8A67"), (3, 2, "#7D4EAB")]:
        ax.annotate("", xy=(xs[b] + 0.48, 2.72), xytext=(xs[a] + 0.48, 4.35),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.8, ls="--", connectionstyle="arc3,rad=0.06"))
    ax.annotate("", xy=(2.95, 4.98), xytext=(2.22, 4.98), arrowprops=dict(arrowstyle="->", color="#0F294A", lw=1.8))
    ax.annotate("", xy=(2.95, 1.78), xytext=(2.22, 1.78), arrowprops=dict(arrowstyle="->", color="#0F294A", lw=1.8))
    ax.text(5.0, 0.15, "Key Property: Circular shifts permute the 4 phases & roll coarse grids → Shift-invariant scorer picks identical physical samples.",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F294A",
            bbox=dict(boxstyle="round,pad=0.32", fc="#EBF5FB", ec="#2E6DB4", lw=0.8))
    plt.tight_layout(pad=0.1)
    plt.savefig(ASSET_DIR / "diag_polyphase_2d.png", dpi=260, bbox_inches="tight")
    plt.close()

    # Diagram 2: 2-Stage Symmetric EquivariantComplexAE (now includes ChebyPolyDec!)
    fig, ax = plt.subplots(figsize=(13.0, 3.85), dpi=260)
    ax.set_xlim(0, 16.5); ax.set_ylim(0, 5.2); ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#EEF4FA", ec="#1E4D8C", tc="#0F294A"):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15", fc=fc, ec=ec, lw=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.1, color="#334155")

    def arrow(x1, y1, x2, y2, lbl="", col="#1E293B", dy=0.20):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5))
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, lbl, ha="center", va="bottom", fontsize=6.8, color="#334155", fontweight="bold")

    y0, bh = 3.25, 1.35
    box(0.15, y0, 1.45, bh, "Input T3", "(B, 6, 32, 32)\ncomplex64", "#F8FAFC", "#475569")
    box(2.05, y0, 1.65, bh, "Enc1 + Act", "Circ. Conv 6→16\nmodReLU", "#EBF5FB", "#1F618D")
    box(4.15, y0, 1.45, bh, "Down1 (PD)", "2×2 LPS\n→ 16×16", "#E8F8F5", "#117A65")
    box(6.05, y0, 1.65, bh, "Enc2 + Act", "Circ. Conv 16→32\nmodReLU", "#EBF5FB", "#1F618D")
    box(8.15, y0, 1.45, bh, "Down2 (PD)", "2×2 LPS\n→ 8×8", "#E8F8F5", "#117A65")
    box(10.05, y0, 1.45, bh, "Bottleneck", "Circ. 32→32\nmodReLU (8×8)", "#F5EEF8", "#6C3483")
    box(11.95, y0, 1.40, bh, "Up2 + Dec2", "IPoly(w2) + Conv\n32→16 (16×16)", "#FEF5E7", "#B9770E")
    box(13.80, y0, 1.40, bh, "Up1 + Dec1", "IPoly(w1) + Conv\n16→6 (32×32)", "#FEF5E7", "#B9770E")
    box(15.50, y0, 0.90, bh, "Out", "(B,6,\n32,32)", "#F8FAFC", "#475569")
    for x1, x2 in [(1.60, 2.05), (3.70, 4.15), (5.60, 6.05), (7.70, 8.15), (9.60, 10.05), (11.50, 11.95), (13.35, 13.80), (15.20, 15.50)]:
        arrow(x1, y0 + bh / 2, x2, y0 + bh / 2)

    ax.annotate("", xy=(12.65, y0 + bh + 0.05), xytext=(8.88, y0 + bh + 0.05),
                arrowprops=dict(arrowstyle="-|>", color="#7D3C98", lw=1.6, ls="--", connectionstyle="arc3,rad=-0.18"))
    ax.text(10.76, 5.02, "Matched Stage-2 parity weights w2 (Claim 3)", ha="center", va="bottom", fontsize=7.3, color="#6C3483", fontweight="bold")
    ax.annotate("", xy=(14.50, y0 - 0.06), xytext=(4.88, y0 - 0.06),
                arrowprops=dict(arrowstyle="-|>", color="#117A65", lw=1.6, ls="--", connectionstyle="arc3,rad=0.14"))
    ax.text(9.70, 2.38, "Matched Stage-1 parity weights w1 (Guarantees Exact Circular Shift Equivariance)",
            ha="center", va="top", fontsize=7.4, color="#117A65", fontweight="bold")

    inset = FancyBboxPatch((0.55, 0.20), 15.40, 1.65, boxstyle="round,pad=0.08,rounding_size=0.18",
                           fc="#F8FAFC", ec="#94A3B8", lw=1.2, ls="--")
    ax.add_patch(inset)
    ax.text(0.85, 1.62, "Inside Each Learnable Polyphase Selector (Shared Weights Across All 4 Phases):",
            fontsize=8.2, fontweight="bold", color="#0F294A")
    box(0.85, 0.38, 2.75, 1.05, "Polyphase Split", "4 phases: (00, 01, 10, 11)\nShape: (B, 4, C, H/2, W/2)", "#FFFFFF", "#2E6DB4")
    box(4.25, 0.38, 3.55, 1.05, "Shared Complex PhaseScorer", "Circ. 3×3 (C→8) + modReLU\n→ 1×1 (8→1) + Global Mean Pool", "#E8F8F5", "#117A65")
    box(8.55, 0.38, 3.65, 1.05, "Complex-to-Real Projection", "Norm | Raw PolyDec (D1–D6)\nChebyPolyDec (Ours) | MLP", "#FEF5E7", "#C05621")
    box(12.95, 0.38, 2.75, 1.05, "Phase Selection", "Train: ST Gumbel (τ: 1.0→0.2)\nEval: Hard argmax → w ∈ R^4", "#F5EEF8", "#6C3483")
    arrow(3.60, 0.90, 4.25, 0.90, "4×", dy=0.06)
    arrow(7.80, 0.90, 8.55, 0.90, "z ∈ C^4", dy=0.06)
    arrow(12.20, 0.90, 12.95, 0.90, "s ∈ R^4", dy=0.06)
    plt.tight_layout(pad=0.05)
    plt.savefig(ASSET_DIR / "diag_arch_2stage.png", dpi=260, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    polish_csv_plots()
    polish_fig6_and_fig7()
    render_math_equations()
    render_diagrams()
    print("All 7 equations, 2 architecture diagrams, and polished plots generated cleanly!")
