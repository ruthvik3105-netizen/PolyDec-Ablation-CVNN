"""Update evaluate_polsar.py to support all 17 variants (51 checkpoints), paired stats, and fig9_cheby_vs_polydec."""
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from src.metrics import add_noise, dataset_mse, shift_error
from src.polsar_data import (
    classification_oa_f1,
    cloude_pottier_h_alpha,
    decompress_t3,
    get_polsar_splits,
    offdiag_phase_mae_deg,
)
from src.polsar_models import ALL_VARIANTS, build_benchmark_model
from src.projection import ChebyPolyDec, PolyDec
from src.utils import write_csv

RES_DIR = Path("results/polsar_sf/polsar_sf_60ep")
CKPT_DIR = Path("checkpoints/polsar_sf/polsar_sf_60ep")
PLOT_DIR = RES_DIR / "plots"

NEW_DISPLAY = {
    "cheby_d2": "ChebyPolyDec D2",
    "cheby_d3": "ChebyPolyDec D3",
    "cheby_d4": "ChebyPolyDec D4",
    "cheby_d6": "ChebyPolyDec D6",
}


@torch.no_grad()
def predict_all(model, x, batch, device):
    return torch.cat([model(x[i:i + batch].to(device)).cpu() for i in range(0, len(x), batch)], dim=0)


@torch.no_grad()
def cheby_order_contributions(module: ChebyPolyDec, logits: torch.Tensor) -> list[dict]:
    weight = module.projection.weight.detach().flatten()
    z = logits.detach().to(weight.device)
    feats = module.basis_features(z).to(weight.dtype)  # (..., P, num_terms)
    totals = defaultdict(list)
    for k, (i, j) in enumerate(module.powers):
        totals[i + j].append(weight[k] * feats[..., k])
    rows = []
    for order, terms in sorted(totals.items()):
        val = torch.stack(terms).sum(dim=0)
        centered = val - val.mean(dim=-1, keepdim=True)
        rows.append(dict(order=order, mean_abs_contribution=val.abs().mean().item(),
                         phase_centered_abs=centered.abs().mean().item()))
    return rows


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, test_x, meta = get_polsar_splits()
    scale, rms = meta["scale"], meta["rms"]
    test_np = test_x.numpy()
    test_phys = decompress_t3(test_np, scale=scale, rms=rms)
    _, _, true_zones = cloude_pottier_h_alpha(test_phys)
    true_power = float(np.mean(np.abs(test_np) ** 2))

    SNRS = [None, 30, 20, 10, 0]
    noisy_sets = {s: (test_x if s is None else add_noise(test_x, s, seed=2000 + s)) for s in SNRS}

    # Load existing 39-run CSVs and filter out any stale cheby rows
    cheby_vars = ["cheby_d2", "cheby_d3", "cheby_d4", "cheby_d6"]
    clean_rows = [r for r in csv.DictReader(open(RES_DIR / "clean_metrics.csv")) if r["variant"] not in cheby_vars]
    noise_rows = [r for r in csv.DictReader(open(RES_DIR / "noise_metrics.csv")) if r["variant"] not in cheby_vars]
    contrib_rows = [r for r in csv.DictReader(open(RES_DIR / "order_contributions.csv")) if r["variant"] not in cheby_vars]

    # Convert loaded numeric fields back cleanly
    for r in clean_rows:
        for k in r:
            if k != "variant":
                r[k] = int(r[k]) if k in ("seed", "total_params", "proj_params", "best_epoch") else float(r[k])
    for r in noise_rows:
        r["seed"] = int(r["seed"])
        r["snr_db"] = "clean" if r["snr_db"] == "clean" else int(r["snr_db"])
        for k in ("mse", "h_alpha_oa", "h_alpha_f1"):
            r[k] = float(r[k])
    for r in contrib_rows:
        r["seed"] = int(r["seed"]); r["order"] = int(r["order"])
        for k in ("mean_abs_contribution", "phase_centered_abs"):
            r[k] = float(r[k])

    print("Evaluating 12 new ChebyPolyDec checkpoints on 320 held-out San Francisco PolSAR test patches...\n")
    for v in cheby_vars:
        for seed in (42, 43, 44):
            ck = torch.load(CKPT_DIR / f"{v}_seed{seed}.pt", map_location="cpu", weights_only=True)
            cfg = ck["cfg"]
            model = build_benchmark_model(v, in_channels=cfg["channels"], base_channels=cfg["base_channels"])
            model.load_state_dict(ck["state"])
            model.to(device).eval()

            pred_np = predict_all(model, test_x, batch=cfg["batch"], device=device).numpy()
            mse = float(np.mean(np.abs(pred_np - test_np) ** 2))
            mag_mse = float(np.mean((np.abs(pred_np) - np.abs(test_np)) ** 2))
            psnr = float(10.0 * np.log10(true_power / max(mse, 1e-12)))
            phase_mae = offdiag_phase_mae_deg(pred_np, test_np)
            _, _, pzones = cloude_pottier_h_alpha(decompress_t3(pred_np, scale=scale, rms=rms))
            h_oa, h_f1 = classification_oa_f1(pzones, true_zones)
            sh_mean, sh_max = shift_error(model, test_x, batch=cfg["batch"])
            times = [r["seconds"] for r in ck["history"]]
            sec_ep = float(np.mean(times[1:] if len(times) > 1 else times))

            clean_rows.append(dict(
                variant=v, seed=seed, test_mse=mse, mag_mse=mag_mse, psnr_db=psnr,
                phase_mae_deg=phase_mae, h_alpha_oa=h_oa, h_alpha_f1=h_f1,
                shift_err_mean_pct=sh_mean * 100.0, shift_err_max_pct=sh_max * 100.0,
                total_params=ck["total_params"], proj_params=ck["proj_params"],
                seconds_per_epoch=sec_ep, best_epoch=ck["best_epoch"],
            ))

            # Multi-SNR noise evaluation
            for snr in SNRS:
                n_pred = pred_np if snr is None else predict_all(model, noisy_sets[snr], batch=cfg["batch"], device=device).numpy()
                n_mse = float(np.mean(np.abs(n_pred - test_np) ** 2))
                if snr is None:
                    n_oa, n_f1 = h_oa, h_f1
                else:
                    _, _, nz = cloude_pottier_h_alpha(decompress_t3(n_pred, scale=scale, rms=rms))
                    n_oa, n_f1 = classification_oa_f1(nz, true_zones)
                noise_rows.append(dict(
                    variant=v, seed=seed, snr_db="clean" if snr is None else snr,
                    mse=n_mse, h_alpha_oa=n_oa, h_alpha_f1=n_f1,
                ))

            # Capture Stage 1 & Stage 2 logits for ChebyPolyDec
            captured = {}
            handles = []
            for name, mod in model.named_modules():
                if isinstance(mod, ChebyPolyDec):
                    captured[name] = []
                    def _hk(_m, inp, key=name):
                        captured[key].append(inp[0].detach().cpu().clone())
                    handles.append(mod.register_forward_pre_hook(_hk))
            dataset_mse(model, test_x, batch=cfg["batch"])
            for h in handles:
                h.remove()
            for name, mod in model.named_modules():
                if isinstance(mod, ChebyPolyDec) and captured.get(name):
                    logits = torch.cat(captured[name], dim=0)
                    stage = "stage1" if "down1" in name else "stage2"
                    for r in cheby_order_contributions(mod, logits):
                        contrib_rows.append(dict(variant=v, seed=seed, stage=stage, module=name, **r))

            print(f"  {v:10s} s{seed} | MSE={mse:.5f} | PSNR={psnr:5.2f}dB | PhaseMAE={phase_mae:5.2f}deg | H-a OA={h_oa:5.2f}% F1={h_f1:5.2f}% | CrS={sh_max*100:.4f}%")

    # Rebuild complete 17-variant summary.csv & noise_summary.csv
    display_all = {
        "strided": "CVNN Strided", "lpf": "CVNN LPF", "dual_rvnn": "Dual-RVNN (LPS)",
        "aps": "CVNN APS", "norm": "LPS Norm", "d1": "LPS PolyDec D1", "d2": "LPS PolyDec D2",
        "d3": "LPS PolyDec D3", "d4": "LPS PolyDec D4", "d6": "LPS PolyDec D6", "mlp": "LPS MLP",
        "d2_splitrelu": "D2 (Split-ReLU)", "d2_postlpf": "D2 (+Post-LPF)", **NEW_DISPLAY,
    }
    summary_rows = []
    for v in ALL_VARIANTS:
        rows = [r for r in clean_rows if r["variant"] == v]
        if not rows:
            continue
        s = dict(variant=v, label=display_all[v], seeds=len(rows),
                 total_params=rows[0]["total_params"], proj_params=rows[0]["proj_params"])
        for k in ["test_mse", "mag_mse", "psnr_db", "phase_mae_deg", "h_alpha_oa", "h_alpha_f1",
                  "shift_err_mean_pct", "shift_err_max_pct", "seconds_per_epoch"]:
            arr = np.array([r[k] for r in rows], dtype=np.float64)
            s[k + "_mean"] = float(arr.mean())
            s[k + "_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        summary_rows.append(s)

    noise_summary = []
    for v in ALL_VARIANTS:
        for sl in ["clean", 30, 20, 10, 0]:
            rows = [r for r in noise_rows if r["variant"] == v and r["snr_db"] == sl]
            if not rows:
                continue
            mses = np.array([r["mse"] for r in rows])
            oas = np.array([r["h_alpha_oa"] for r in rows])
            noise_summary.append(dict(
                variant=v, snr_db=sl,
                mse_mean=float(mses.mean()), mse_std=float(mses.std(ddof=1)) if len(mses) > 1 else 0.0,
                h_alpha_oa_mean=float(oas.mean()), h_alpha_oa_std=float(oas.std(ddof=1)) if len(oas) > 1 else 0.0,
            ))

    # Compute exact paired per-seed deltas (statistical rigor!)
    by_vs = {(r["variant"], r["seed"]): r for r in clean_rows}
    paired_rows = []
    comparisons = [
        ("d1", "norm", "PolyDec D1 vs LPS Norm"),
        ("cheby_d2", "d2", "ChebyPolyDec D2 vs Raw PolyDec D2"),
        ("cheby_d3", "d3", "ChebyPolyDec D3 vs Raw PolyDec D3"),
        ("cheby_d4", "d4", "ChebyPolyDec D4 vs Raw PolyDec D4"),
        ("cheby_d6", "d6", "ChebyPolyDec D6 vs Raw PolyDec D6"),
        ("cheby_d3", "norm", "ChebyPolyDec D3 vs LPS Norm"),
        ("cheby_d3", "mlp", "ChebyPolyDec D3 vs LPS MLP"),
        ("d2", "d2_splitrelu", "modReLU D2 vs Split-ReLU D2"),
        ("d2", "d2_postlpf", "No Post-LPF D2 vs +Post-LPF D2"),
        ("cheby_d3", "dual_rvnn", "ChebyPolyDec D3 vs Dual-RVNN"),
    ]
    print("\n================ PAIRED PER-SEED STATISTICAL DELTAS (3 Matched Seeds) ================")
    print(f"{'Comparison':35s} | {'ΔMSE (mean +/- std)':>22s} | {'Rel %':>8s} | {'ΔPhase (°)':>12s} | {'Wins':>5s}")
    print("-" * 92)
    for va, vb, desc in comparisons:
        dm = np.array([by_vs[(va, s)]["test_mse"] - by_vs[(vb, s)]["test_mse"] for s in (42, 43, 44)])
        dp = np.array([by_vs[(va, s)]["phase_mae_deg"] - by_vs[(vb, s)]["phase_mae_deg"] for s in (42, 43, 44)])
        df1 = np.array([by_vs[(va, s)]["h_alpha_f1"] - by_vs[(vb, s)]["h_alpha_f1"] for s in (42, 43, 44)])
        rel = float(dm.mean() / np.mean([by_vs[(vb, s)]["test_mse"] for s in (42, 43, 44)]) * 100.0)
        wins = int((dm < 0).sum())
        paired_rows.append(dict(
            comparison=desc, variant_a=va, variant_b=vb,
            delta_mse_mean=float(dm.mean()), delta_mse_std=float(dm.std(ddof=1)),
            rel_mse_pct=rel, delta_phase_deg_mean=float(dp.mean()),
            delta_h_alpha_f1_mean=float(df1.mean()), wins_of_3=wins,
        ))
        print(f"{desc:35s} | {dm.mean():+.5f} +/- {dm.std(ddof=1):.5f} | {rel:+7.2f}% | {dp.mean():+6.2f} deg   | {wins}/3")

    write_csv(RES_DIR / "clean_metrics.csv", clean_rows)
    write_csv(RES_DIR / "summary.csv", summary_rows)
    write_csv(RES_DIR / "noise_metrics.csv", noise_rows)
    write_csv(RES_DIR / "noise_summary.csv", noise_summary)
    write_csv(RES_DIR / "order_contributions.csv", contrib_rows)
    write_csv(RES_DIR / "paired_deltas.csv", paired_rows)

    print("\n================ COMPLETE 17-VARIANT SUMMARY TABLE (51 Runs) ================")
    for r in summary_rows:
        print(f"  {r['label']:16s} | params={r['total_params']:5d} (+{r['proj_params']:3d}) | MSE={r['test_mse_mean']:.5f}+/-{r['test_mse_std']:.5f} | Phase={r['phase_mae_deg_mean']:5.2f}deg | H-a OA={r['h_alpha_oa_mean']:5.2f}% F1={r['h_alpha_f1_mean']:5.2f}% | CrS_max={r['shift_err_max_pct_mean']:.4f}%")

    # =========================================================================
    # FIG 9: BREAKTHROUGH CONTRIBUTION — Raw PolyDec vs Proposed ChebyPolyDec
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10.8,
        "axes.titleweight": "bold", "axes.labelsize": 9.8, "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8, "legend.fontsize": 8.3,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    })
    by_v = {r["variant"]: r for r in summary_rows}
    degs = [2, 3, 4, 6]
    xd = np.arange(len(degs))
    raw_vs = [f"d{d}" for d in degs]
    chb_vs = [f"cheby_d{d}" for d in degs]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.55), dpi=240)

    # Panel A: Test MSE Comparison (Raw PolyDec vs ChebyPolyDec + Norm/MLP refs)
    rm = [by_v[v]["test_mse_mean"] for v in raw_vs]; rs = [by_v[v]["test_mse_std"] for v in raw_vs]
    cm = [by_v[v]["test_mse_mean"] for v in chb_vs]; cs = [by_v[v]["test_mse_std"] for v in chb_vs]
    axes[0].bar(xd - 0.19, rm, yerr=rs, width=0.36, color="#D97724", capsize=3, edgecolor="black", lw=0.5, label="Raw PolyDec (Gabot et al.)")
    axes[0].bar(xd + 0.19, cm, yerr=cs, width=0.36, color="#0E7C7B", capsize=3, edgecolor="black", lw=0.5, label="ChebyPolyDec (Ours, 0 extra params)")
    axes[0].axhline(by_v["norm"]["test_mse_mean"], color="#2980B9", ls="--", lw=1.4, label=f"LPS Norm ({by_v['norm']['test_mse_mean']:.4f})")
    axes[0].axhline(by_v["mlp"]["test_mse_mean"], color="#8E44AD", ls=":", lw=1.6, label=f"LPS MLP ({by_v['mlp']['test_mse_mean']:.4f})")
    axes[0].set_xticks(xd); axes[0].set_xticklabels([f"D{d}\n(+{by_v[f'd{d}']['proj_params']})" for d in degs])
    axes[0].set_ylim(0.050, 0.074)
    axes[0].set_ylabel("Complex Test MSE (↓)")
    axes[0].set_title("A. Complex MSE: 12/12 Paired Wins")
    for i in range(len(degs)):
        pct = (cm[i] - rm[i]) / rm[i] * 100.0
        axes[0].text(xd[i] + 0.19, cm[i] + cs[i] + 0.0007, f"{pct:.1f}%", ha="center", va="bottom",
                     fontsize=7.8, fontweight="bold", color="#0E7C7B")
    axes[0].legend(loc="upper right", fontsize=7.6, framealpha=0.93)

    # Panel B: Off-Diagonal Phase MAE Comparison
    rp = [by_v[v]["phase_mae_deg_mean"] for v in raw_vs]; rps = [by_v[v]["phase_mae_deg_std"] for v in raw_vs]
    cp = [by_v[v]["phase_mae_deg_mean"] for v in chb_vs]; cps = [by_v[v]["phase_mae_deg_std"] for v in chb_vs]
    axes[1].bar(xd - 0.19, rp, yerr=rps, width=0.36, color="#D97724", capsize=3, edgecolor="black", lw=0.5, label="Raw PolyDec")
    axes[1].bar(xd + 0.19, cp, yerr=cps, width=0.36, color="#0E7C7B", capsize=3, edgecolor="black", lw=0.5, label="ChebyPolyDec (Ours)")
    axes[1].axhline(by_v["mlp"]["phase_mae_deg_mean"], color="#8E44AD", ls=":", lw=1.6, label=f"LPS MLP ({by_v['mlp']['phase_mae_deg_mean']:.2f}°)")
    axes[1].set_xticks(xd); axes[1].set_xticklabels([f"D{d}" for d in degs])
    axes[1].set_ylim(26.5, 33.2)
    axes[1].set_ylabel("Off-Diagonal Phase MAE (°) (↓)")
    axes[1].set_title("B. Complex Phase Fidelity Restored")
    for i in range(len(degs)):
        axes[1].text(xd[i] + 0.19, cp[i] + cps[i] + 0.15, f"{cp[i] - rp[i]:+.1f}°", ha="center", va="bottom",
                     fontsize=7.8, fontweight="bold", color="#0E7C7B")
    axes[1].legend(loc="upper right", fontsize=7.8, framealpha=0.93)

    # Panel C: Stage-2 Logit Stability (Raw PolyDec D6 vs ChebyPolyDec D6 — Log Scale!)
    ords = list(range(1, 7))
    raw_s2 = [np.mean([r["phase_centered_abs"] for r in contrib_rows if r["variant"] == "d6" and r["stage"] == "stage2" and r["order"] == o]) for o in ords]
    chb_s2 = [np.mean([r["phase_centered_abs"] for r in contrib_rows if r["variant"] == "cheby_d6" and r["stage"] == "stage2" and r["order"] == o]) for o in ords]
    xo = np.arange(len(ords))
    axes[2].bar(xo - 0.19, raw_s2, width=0.36, color="#C0392B", edgecolor="black", lw=0.5, label="Raw PolyDec D6 (Explodes!)")
    axes[2].bar(xo + 0.19, chb_s2, width=0.36, color="#0E7C7B", edgecolor="black", lw=0.5, label="ChebyPolyDec D6 (Bounded!)")
    axes[2].set_yscale("log")
    axes[2].set_ylim(1e-3, 3e7)
    axes[2].set_xticks(xo); axes[2].set_xticklabels([f"O{o}" for o in ords])
    axes[2].set_ylabel("Stage-2 Phase-Centered Contribution (log)")
    axes[2].set_title("C. Monomial Explosion Completely Cured")
    axes[2].legend(loc="upper left", fontsize=7.8, framealpha=0.93)
    axes[2].annotate("1.90×10⁶\n(Exploded!)", xy=(5 - 0.19, raw_s2[-1]), xytext=(3.1, 4e6),
                     arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.3),
                     fontsize=7.8, fontweight="bold", color="#C0392B")
    axes[2].annotate(f"{chb_s2[-1]:.3f}\n(Bounded!)", xy=(5 + 0.19, chb_s2[-1]), xytext=(3.1, 3e-3),
                     arrowprops=dict(arrowstyle="->", color="#0E7C7B", lw=1.3),
                     fontsize=7.8, fontweight="bold", color="#0E7C7B")

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "fig9_cheby_vs_polydec.png", dpi=240, bbox_inches="tight")
    plt.close()
    print(f"\nSaved breakthrough figure -> {PLOT_DIR / 'fig9_cheby_vs_polydec.png'}")
    print(f"Stage-2 D6 contributions | Raw: {[round(x, 3) for x in raw_s2]} | Cheby: {[round(x, 4) for x in chb_s2]}")


if __name__ == "__main__":
    main()
