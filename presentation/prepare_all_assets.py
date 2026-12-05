import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Render all LaTeX equations, vector diagrams, and polished figures for the 18-slide deck."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import torch

from src.polsar_data import get_polsar_splits, decompress_t3, t3_to_pauli_rgb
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

    # --- FIG 1 ---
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
    axes[2].set_title("C. Numerical Shift Equivariance Check")
    for idx, (v, val) in enumerate(zip(core, vals)):
        txt = "0.01%*" if v == "aps" else ("0.00%" if val < 1e-3 else f"{val:.1f}%")
        axes[2].text(idx, val + max(vals) * 0.03, txt, ha="center", va="bottom", fontsize=7.3, fontweight="bold", rotation=90 if val < 1.0 else 0)
    axes[2].text(0.98, 0.88, "*APS worst single error:\n12.75% in s42 (mean-max 4.25%)\nLPS max observed: 0.0046%", transform=axes[2].transAxes,
                 ha="right", va="top", fontsize=7.1, color="#1F4E79",
                 bbox=dict(boxstyle="round,pad=0.26", fc="#EBF5FB", ec="#2980B9", lw=0.7))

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

    # --- FIG 8 (Refined neutral title in Panel B) ---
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
    axes[0].set_title("A. Stage-2 Monomial Growth (Raw PolyDec D6)")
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
    axes[1].set_title("B. Inference-Time Order Masking Impact")
    axes[1].legend(ncol=5, loc="upper right", fontsize=8, framealpha=0.94)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "fig8_order_importance.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 9 (Exact 2-decimal % labels including -9.55%, disciplined titles) ---
    degs = [2, 3, 4, 6]
    xd = np.arange(len(degs))
    raw_vs = [f"d{d}" for d in degs]; chb_vs = [f"cheby_d{d}" for d in degs]
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.45), dpi=240)

    rm = [summary[v]["test_mse_mean"] for v in raw_vs]; rs = [summary[v]["test_mse_std"] for v in raw_vs]
    cm = [summary[v]["test_mse_mean"] for v in chb_vs]; cs = [summary[v]["test_mse_std"] for v in chb_vs]
    axes[0].bar(xd - 0.19, rm, yerr=rs, width=0.36, color="#D97724", capsize=3, edgecolor="black", lw=0.5, label="Raw PolyDec (Gabot et al.)")
    axes[0].bar(xd + 0.19, cm, yerr=cs, width=0.36, color="#0E7C7B", capsize=3, edgecolor="black", lw=0.5, label="ChebyPolyDec (Same params as raw)")
    axes[0].axhline(summary["norm"]["test_mse_mean"], color="#2980B9", ls="--", lw=1.4, label=f"LPS Norm ({summary['norm']['test_mse_mean']:.4f})")
    axes[0].axhline(summary["mlp"]["test_mse_mean"], color="#8E44AD", ls=":", lw=1.6, label=f"LPS MLP ({summary['mlp']['test_mse_mean']:.4f})")
    axes[0].set_xticks(xd); axes[0].set_xticklabels([f"D{d}\n(+{int(summary[f'd{d}']['proj_params'])})" for d in degs])
    axes[0].set_ylim(0.050, 0.0745); axes[0].set_ylabel("Complex Test MSE (↓)")
    axes[0].set_title("A. Complex MSE: 12/12 Paired Wins")
    for i in range(len(degs)):
        pct = (cm[i] - rm[i]) / rm[i] * 100.0
        axes[0].text(xd[i] + 0.19, cm[i] + cs[i] + 0.0007, f"{pct:.2f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0E7C7B")
    axes[0].legend(loc="upper right", fontsize=7.5, framealpha=0.94)

    rp = [summary[v]["phase_mae_deg_mean"] for v in raw_vs]; rps = [summary[v]["phase_mae_deg_std"] for v in raw_vs]
    cp = [summary[v]["phase_mae_deg_mean"] for v in chb_vs]; cps = [summary[v]["phase_mae_deg_std"] for v in chb_vs]
    axes[1].bar(xd - 0.19, rp, yerr=rps, width=0.36, color="#D97724", capsize=3, edgecolor="black", lw=0.5, label="Raw PolyDec")
    axes[1].bar(xd + 0.19, cp, yerr=cps, width=0.36, color="#0E7C7B", capsize=3, edgecolor="black", lw=0.5, label="ChebyPolyDec (Ours)")
    axes[1].axhline(summary["mlp"]["phase_mae_deg_mean"], color="#8E44AD", ls=":", lw=1.6, label=f"LPS MLP ({summary['mlp']['phase_mae_deg_mean']:.2f}°)")
    axes[1].set_xticks(xd); axes[1].set_xticklabels([f"D{d}" for d in degs])
    axes[1].set_ylim(26.5, 33.4); axes[1].set_ylabel("Off-Diagonal Phase MAE (°) (↓)")
    axes[1].set_title("B. Complex Phase Fidelity Improved")
    for i in range(len(degs)):
        axes[1].text(xd[i] + 0.19, cp[i] + cps[i] + 0.16, f"{cp[i] - rp[i]:+.2f}°", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0E7C7B")
    axes[1].legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    ords = list(range(1, 7))
    raw_s2 = [np.mean([float(r["phase_centered_abs"]) for r in contrib_rows if r["variant"] == "d6" and r["stage"] == "stage2" and int(r["order"]) == o]) for o in ords]
    chb_s2 = [np.mean([float(r["phase_centered_abs"]) for r in contrib_rows if r["variant"] == "cheby_d6" and r["stage"] == "stage2" and int(r["order"]) == o]) for o in ords]
    xo = np.arange(len(ords))
    axes[2].bar(xo - 0.19, raw_s2, width=0.36, color="#C0392B", edgecolor="black", lw=0.5, label="Raw PolyDec D6 (Unbounded)")
    axes[2].bar(xo + 0.19, chb_s2, width=0.36, color="#0E7C7B", edgecolor="black", lw=0.5, label="ChebyPolyDec D6 (Bounded Basis)")
    axes[2].set_yscale("log"); axes[2].set_ylim(1e-3, 4e7)
    axes[2].set_xticks(xo); axes[2].set_xticklabels([f"O{o}" for o in ords])
    axes[2].set_ylabel("Stage-2 Phase-Centered Contribution (log)")
    axes[2].set_title("C. Stage-2 Contribution Scale (D6)")
    axes[2].legend(loc="upper left", fontsize=7.5, framealpha=0.94)
    axes[2].annotate("1.90×10⁶", xy=(5 - 0.19, raw_s2[-1]), xytext=(3.1, 4.5e6),
                     arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.3),
                     fontsize=7.8, fontweight="bold", color="#C0392B",
                     bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#C0392B", lw=0.7))
    axes[2].annotate("0.186\n(10⁷× lower)", xy=(5 + 0.19, chb_s2[-1]), xytext=(0.45, 5e2),
                     arrowprops=dict(arrowstyle="->", color="#0E7C7B", lw=1.3, connectionstyle="arc3,rad=0.18"),
                     fontsize=7.7, fontweight="bold", color="#0E7C7B",
                     bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F5", ec="#0E7C7B", lw=0.7))
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "fig9_cheby_vs_polydec.png", dpi=240, bbox_inches="tight")
    plt.close()


def polish_model_plots():
    set_style()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, test_x, meta = get_polsar_splits()
    scale, rms = meta["scale"], meta["rms"]
    test_np = test_x.numpy()
    test_phys = decompress_t3(test_np, scale=scale, rms=rms)
    pauli_var = np.var(test_phys[:, :3].real, axis=(2, 3)).sum(axis=1)
    best_patch_idx = int(np.argsort(pauli_var)[int(0.88 * len(pauli_var))])

    def load_s42(v):
        ck = torch.load(Path("checkpoints/polsar_sf/polsar_sf_60ep") / f"{v}_seed42.pt", map_location="cpu", weights_only=True)
        m = build_benchmark_model(v, in_channels=ck["cfg"]["channels"], base_channels=ck["cfg"]["base_channels"])
        m.load_state_dict(ck["state"])
        return m.to(device).eval()

    @torch.no_grad()
    def pred_one(v):
        m = load_s42(v)
        return m(test_x[best_patch_idx:best_patch_idx + 1].to(device)).cpu().numpy()[0]

    # --- FIG 5 (Now includes Raw PolyDec D3 & Proposed ChebyPolyDec D3 side-by-side!) ---
    qual_vars = ["dual_rvnn", "lpf", "d2_splitrelu", "d3", "cheby_d3", "mlp"]
    gt_p = test_np[best_patch_idx]
    gt_rgb, vmax_rgb = t3_to_pauli_rgb(test_phys[best_patch_idx])
    cols_q = [("Ground Truth", gt_p, gt_rgb)]
    for v in qual_vars:
        pr = pred_one(v)
        pr_rgb, _ = t3_to_pauli_rgb(decompress_t3(pr, scale=scale, rms=rms), vmax=vmax_rgb)
        lbl = "Cheby D3 (Ours)" if v == "cheby_d3" else ("Raw PolyDec D3" if v == "d3" else DISPLAY_NAMES[v])
        cols_q.append((lbl, pr, pr_rgb))
    err_maps = [np.sqrt(np.mean(np.abs(pr - gt_p) ** 2, axis=0)) for _, pr, _ in cols_q]
    err_vmax = float(np.percentile(np.stack(err_maps[1:]), 99))

    fig, axes = plt.subplots(3, len(cols_q), figsize=(2.15 * len(cols_q), 6.5), dpi=220)
    for j, (title, arr, rgb) in enumerate(cols_q):
        axes[0, j].imshow(rgb)
        axes[0, j].set_title(title, fontsize=9, fontweight="bold", color="#0E7C7B" if "Ours" in title else "#0F294A")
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
    fig.suptitle(f"Qualitative PolSAR Reconstruction Example (San Francisco Test Patch #{best_patch_idx})", fontsize=11.2, fontweight="bold", y=1.01)
    plt.savefig(PLOT_DIR / "fig5_qualitative_polsar_recon.png", dpi=220, bbox_inches="tight")
    plt.close()

    # --- FIG 6 (Visual Verification — not "Visual Proof") ---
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
    fig.suptitle("Visual Verification of Circular Shift Equivariance (Odd Shift $\\Delta=(+3,+5)$, Single Test Patch)", fontsize=10.8, fontweight="bold", y=1.03)
    plt.savefig(PLOT_DIR / "fig6_shift_equivariance_visual.png", dpi=240, bbox_inches="tight")
    plt.close()

    # --- FIG 7 (Accurate spectral attenuation labels — no "Half-Nyquist Notch") ---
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
        ("d2_postlpf", "D2 + Post-LPF (HF Attenuated)", "#D35400", "-.", 2.0),
        ("lpf", "BlurPool LPF (Severe HF Drop)", "#C0392B", ":", 2.0),
    ]:
        axes[1].plot(freqs, profs[key][1], label=lbl, color=col, ls=ls, lw=lw)
    axes[1].axvline(0.5, color="#555555", ls="--", lw=1.0, alpha=0.75)
    axes[1].text(0.47, 4.35, "$\\omega = \\pi/2$\nreference", ha="right", va="top", fontsize=8, color="#444444")
    axes[1].set_xlabel("Normalized Radial Spatial Frequency ($\\omega / \\pi$)")
    axes[1].set_ylabel("Mean 2D-FFT Log Power $\\log_{10}(1+|X(\\omega)|^2)$")
    axes[1].set_title("B. 2D-FFT Radial Power Spectrum")
    axes[1].legend(fontsize=7.6, loc="upper right", framealpha=0.92)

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
    # Matches exact implementations in src/polsar_models.py & src/projection.py!
    eqs = {
        "eq_modrelu.png": (r"$\mathrm{modReLU}(z) = \mathrm{ReLU}(r + b)\,\frac{z}{r},\;\; r=\sqrt{a^2+b^2+\varepsilon}\;\;(\mathrm{preserves\ phase\ when\ output\ }\neq 0)$", 12.2, "#0F294A", 9.0),
        "eq_splitrelu.png": (r"$\mathrm{SplitReLU}(z) = \mathrm{ReLU}(\Re(z)) + j\,\mathrm{ReLU}(\Im(z)) \quad (\mathrm{collapses\ nonzero\ }\theta \to [0,\frac{\pi}{2}])$", 12.2, "#9A3412", 9.0),
        "eq_wirtinger.png": (r"$\frac{\partial L}{\partial z^*} = \frac{1}{2}\left(\frac{\partial L}{\partial a} + j\,\frac{\partial L}{\partial b}\right), \quad z = a + jb \in \mathbb{C}, \; L:\mathbb{C}^N \to \mathbb{R}$", 13.0, "#1E3A5F", 8.0),
        "eq_polydec.png": (r"$\mathrm{PolyDec}_l(\mathbf{z}) = \beta + \sum_{m=1}^{M}\sum_{i=0}^{m} \theta_{m,i}\, a_l^{\,i}\, b_l^{\,m-i}, \quad a_l=\Re(z_l),\; b_l=\Im(z_l)$", 13.8, "#0F294A", 8.2),
        "eq_mlp.png": (r"$\mathrm{MLP}_l(\mathbf{z}) = W_2\,\mathrm{ReLU}\!\left(W_1 [\Re(z_l),\;\Im(z_l)]^T + \mathbf{b}_1\right) + b_2$", 13.5, "#4A1D6B", 8.0),
        "eq_compress.png": (r"$\mathcal{C}(z) = \log\!\left(1 + \frac{|z|}{s}\right)e^{j\arg(z)} \;\Longleftrightarrow\; \mathcal{C}^{-1}(w) = s\left(e^{|w|}-1\right)e^{j\arg(w)}$", 13.5, "#0F294A", 8.0),
        "eq_cheby.png": (r"$r_l=\sqrt{a_l^2+b_l^2+\varepsilon},\;\;\tilde{z}_l = \frac{\tanh(r_l)}{r_l}\,z_l = \tilde{a}_l + j\tilde{b}_l,\qquad \mathrm{ChebyPolyDec}_l(\mathbf{z}) = \beta + \sum_{m=1}^{M}\sum_{i=0}^{m}\theta_{m,i}\,T_i(\tilde{a}_l)\,T_{m-i}(\tilde{b}_l)$", 12.4, "#0F294A", 12.4),
    }
    for fname, (tex, fsz, col, fw) in eqs.items():
        fig = plt.figure(figsize=(fw, 0.76), dpi=300)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        ax.text(0.5, 0.5, tex, fontsize=fsz, color=col, ha="center", va="center")
        plt.savefig(ASSET_DIR / fname, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
        plt.close()


if __name__ == "__main__":
    polish_csv_plots()
    polish_model_plots()
    render_math_equations()
    print("Updated fig1, fig5 (with Cheby D3!), fig6, fig7, fig8, fig9 & exact LaTeX equations cleanly!")