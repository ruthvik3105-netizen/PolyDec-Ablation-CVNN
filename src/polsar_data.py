"""Real RADARSAT-2 San Francisco PolSAR (T3) dataset loader & polarimetric physics.

Loads the 1800x1380 full-polarimetric C-band coherency matrix T3:
  channels = [T11, T22, T33, T12, T13, T23] as complex64 (6, H, W)
Applies invertible, phase-preserving complex log-magnitude compression calibrated
strictly on the training split, and provides Pauli RGB rendering and exact
Cloude-Pottier H-alpha unsupervised polarimetric decomposition (Gabot et al. Sec. 4.4).
"""
from pathlib import Path
import numpy as np
import torch

DEFAULT_T3_DIR = Path("data/polsar_raw/RADARSAT-2 San Francisco/T3")
SCENE_H, SCENE_W = 1800, 1380


def load_raw_t3(t3_dir: str | Path = DEFAULT_T3_DIR) -> np.ndarray:
    """Return raw 6-channel complex64 T3 array of shape (6, 1800, 1380)."""
    root = Path(t3_dir)
    if not (root / "T11.bin").exists():
        raise FileNotFoundError(f"PolSAR T3 binaries not found in {root}")

    def _f32(name: str) -> np.ndarray:
        arr = np.fromfile(root / name, dtype="<f4")
        if arr.size != SCENE_H * SCENE_W:
            raise ValueError(f"{name}: expected {SCENE_H * SCENE_W} floats, got {arr.size}")
        return arr.reshape(SCENE_H, SCENE_W)

    t11 = _f32("T11.bin").astype(np.complex64)
    t22 = _f32("T22.bin").astype(np.complex64)
    t33 = _f32("T33.bin").astype(np.complex64)
    t12 = (_f32("T12_real.bin") + 1j * _f32("T12_imag.bin")).astype(np.complex64)
    t13 = (_f32("T13_real.bin") + 1j * _f32("T13_imag.bin")).astype(np.complex64)
    t23 = (_f32("T23_real.bin") + 1j * _f32("T23_imag.bin")).astype(np.complex64)
    return np.stack([t11, t22, t33, t12, t13, t23], axis=0)


def compress_t3(x: np.ndarray, scale: float, rms: float = 1.0) -> np.ndarray:
    """Invertible phase-preserving complex log-compression: log(1+|z|/s)*exp(j*arg(z))."""
    out = np.empty_like(x, dtype=np.complex64)
    # Real non-negative diagonal powers (T11, T22, T33)
    diag = np.maximum(x[..., :3, :, :].real, 0.0)
    out[..., :3, :, :] = np.log1p(diag / scale).astype(np.complex64)
    # Complex off-diagonal cross-correlations (T12, T13, T23): preserve exact phase
    off = x[..., 3:, :, :]
    mag = np.abs(off)
    unit = np.where(mag > 1e-12, off / np.maximum(mag, 1e-12), 0.0 + 0.0j)
    out[..., 3:, :, :] = (np.log1p(mag / scale) * unit).astype(np.complex64)
    return (out / rms).astype(np.complex64)


def decompress_t3(w: np.ndarray, scale: float, rms: float = 1.0) -> np.ndarray:
    """Inverse of compress_t3, returning physical Hermitian-ready 6-ch T3."""
    u = w * rms
    out = np.empty_like(u, dtype=np.complex64)
    out[..., :3, :, :] = (scale * np.expm1(np.clip(u[..., :3, :, :].real, 0.0, 10.0))).astype(np.complex64)
    off = u[..., 3:, :, :]
    mag = np.abs(off)
    unit = np.where(mag > 1e-12, off / np.maximum(mag, 1e-12), 0.0 + 0.0j)
    out[..., 3:, :, :] = (scale * np.expm1(np.clip(mag, 0.0, 10.0)) * unit).astype(np.complex64)
    return out


def t3_to_pauli_rgb(t3_6ch: np.ndarray, vmax: tuple[float, float, float] | None = None) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Convert raw physical 6-ch T3 (6, H, W) to Pauli RGB (H, W, 3) in [0, 1].
    Red = sqrt(T22) [double-bounce], Green = sqrt(T33) [volume], Blue = sqrt(T11) [surface].
    """
    r = np.log1p(np.sqrt(np.maximum(t3_6ch[1].real, 0.0)) * 5.0)
    g = np.log1p(np.sqrt(np.maximum(t3_6ch[2].real, 0.0)) * 5.0)
    b = np.log1p(np.sqrt(np.maximum(t3_6ch[0].real, 0.0)) * 5.0)
    if vmax is None:
        vmax = (float(np.percentile(r, 98)), float(np.percentile(g, 98)), float(np.percentile(b, 98)))
    rgb = np.stack([
        np.clip(r / max(vmax[0], 1e-6), 0.0, 1.0),
        np.clip(g / max(vmax[1], 1e-6), 0.0, 1.0),
        np.clip(b / max(vmax[2], 1e-6), 0.0, 1.0),
    ], axis=-1)
    return rgb.astype(np.float32), vmax


def cloude_pottier_h_alpha(t3_6ch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Cloude-Pottier entropy H in [0,1], mean alpha in [0,90] deg, and 8-zone IDs.

    Accepts shape (6, H, W) or (N, 6, H, W) of physical T3 values.
    Zone encoding (0..7 corresponding to standard feasible Cloude-Pottier zones Z1,Z2,Z4..Z9):
      0: Z9 (H<0.5, a<42.5)  Low-entropy surface
      1: Z8 (H<0.5, 42.5<=a<47.5) Low-entropy dipole
      2: Z7 (H<0.5, a>=47.5) Low-entropy double-bounce
      3: Z6 (0.5<=H<0.9, a<40) Med-entropy surface
      4: Z5 (0.5<=H<0.9, 40<=a<50) Med-entropy vegetation
      5: Z4 (0.5<=H<0.9, a>=50) Med-entropy multiple
      6: Z2 (H>=0.9, a<55) High-entropy vegetation
      7: Z1 (H>=0.9, a>=55) High-entropy multiple
    """
    squeeze = t3_6ch.ndim == 3
    arr = t3_6ch[None] if squeeze else t3_6ch
    n, _, h, w = arr.shape
    # Build (N*H*W, 3, 3) Hermitian matrices
    flat = arr.transpose(0, 2, 3, 1).reshape(-1, 6)
    mats = np.zeros((flat.shape[0], 3, 3), dtype=np.complex64)
    mats[:, 0, 0] = np.maximum(flat[:, 0].real, 1e-12)
    mats[:, 1, 1] = np.maximum(flat[:, 1].real, 1e-12)
    mats[:, 2, 2] = np.maximum(flat[:, 2].real, 1e-12)
    mats[:, 0, 1] = flat[:, 3]; mats[:, 1, 0] = np.conj(flat[:, 3])
    mats[:, 0, 2] = flat[:, 4]; mats[:, 2, 0] = np.conj(flat[:, 4])
    mats[:, 1, 2] = flat[:, 5]; mats[:, 2, 1] = np.conj(flat[:, 5])

    # Process in chunks to keep RAM modest
    chunk = 100_000
    H_out = np.empty(flat.shape[0], dtype=np.float32)
    A_out = np.empty(flat.shape[0], dtype=np.float32)
    inv_ln3 = 1.0 / np.log(3.0)
    for start in range(0, flat.shape[0], chunk):
        end = min(start + chunk, flat.shape[0])
        evals, evecs = np.linalg.eigh(mats[start:end])
        evals = np.maximum(evals, 1e-12)
        probs = evals / evals.sum(axis=-1, keepdims=True)
        H_out[start:end] = -(probs * np.log(np.maximum(probs, 1e-12))).sum(axis=-1) * inv_ln3
        u0_mag = np.clip(np.abs(evecs[:, 0, :]), 0.0, 1.0)
        alphas_deg = np.degrees(np.arccos(u0_mag))
        A_out[start:end] = (probs * alphas_deg).sum(axis=-1)

    H_map = np.clip(H_out.reshape(n, h, w), 0.0, 1.0)
    A_map = np.clip(A_out.reshape(n, h, w), 0.0, 90.0)

    zones = np.zeros_like(H_map, dtype=np.int32)
    low = H_map < 0.5
    med = (H_map >= 0.5) & (H_map < 0.9)
    high = H_map >= 0.9
    zones[low & (A_map < 42.5)] = 0
    zones[low & (A_map >= 42.5) & (A_map < 47.5)] = 1
    zones[low & (A_map >= 47.5)] = 2
    zones[med & (A_map < 40.0)] = 3
    zones[med & (A_map >= 40.0) & (A_map < 50.0)] = 4
    zones[med & (A_map >= 50.0)] = 5
    zones[high & (A_map < 55.0)] = 6
    zones[high & (A_map >= 55.0)] = 7

    if squeeze:
        return H_map[0], A_map[0], zones[0]
    return H_map, A_map, zones


def classification_oa_f1(pred_zones: np.ndarray, true_zones: np.ndarray, num_classes: int = 8) -> tuple[float, float]:
    """Return (Overall Accuracy %, Macro F1 % over classes present in ground truth)."""
    p = pred_zones.reshape(-1)
    t = true_zones.reshape(-1)
    oa = float((p == t).mean()) * 100.0
    f1s = []
    for c in range(num_classes):
        t_c = (t == c)
        if not t_c.any():
            continue
        p_c = (p == c)
        tp = int((t_c & p_c).sum())
        fp = int((~t_c & p_c).sum())
        fn = int((t_c & ~p_c).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1s)) * 100.0 if f1s else 0.0
    return oa, macro_f1


def offdiag_phase_mae_deg(pred_6ch: np.ndarray, true_6ch: np.ndarray) -> float:
    """Mean absolute circular phase error (degrees) on complex off-diagonals T12, T13, T23."""
    p = pred_6ch[..., 3:, :, :]
    t = true_6ch[..., 3:, :, :]
    # Power-weighted / valid-magnitude mask so pure zero-magnitude noise doesn't bias phase
    mag_t = np.abs(t)
    mask = mag_t > np.percentile(mag_t, 5)
    diff = np.angle(p[mask] * np.conj(t[mask]))
    return float(np.degrees(np.abs(diff)).mean())


def get_polsar_splits(
    t3_dir: str | Path = DEFAULT_T3_DIR,
    patch_size: int = 32,
    tile_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Build leak-free spatially disjoint macro-tile Train/Val/Test splits of San Francisco PolSAR.

    Each 128x128 macro-tile is assigned wholly to Train (70%), Val (15%), or Test (15%)
    in a spatially uniform grid so every split covers Ocean, Urban, and Vegetation with
    zero pixel overlap. Compression scale & RMS are calibrated on Train ONLY.
    """
    if tile_size % patch_size != 0:
        raise ValueError("tile_size must be a multiple of patch_size")
    raw = load_raw_t3(t3_dir)
    n_tr = raw.shape[1] // tile_size  # 14
    n_tc = raw.shape[2] // tile_size  # 10
    sub = tile_size // patch_size     # 4 -> 16 patches/tile

    split_grid = np.zeros((n_tr, n_tc), dtype=np.int32)  # 0=train, 1=val, 2=test
    raw_splits = {0: [], 1: [], 2: []}
    for tr in range(n_tr):
        for tc in range(n_tc):
            b = (tr * 7 + tc * 3) % 20
            sid = 0 if b < 14 else (1 if b < 17 else 2)
            split_grid[tr, tc] = sid
            r0, c0 = tr * tile_size, tc * tile_size
            for sr in range(sub):
                for sc in range(sub):
                    pr = r0 + sr * patch_size
                    pc = c0 + sc * patch_size
                    raw_splits[sid].append(raw[:, pr:pr + patch_size, pc:pc + patch_size])

    raw_train = np.stack(raw_splits[0], axis=0)
    raw_val = np.stack(raw_splits[1], axis=0)
    raw_test = np.stack(raw_splits[2], axis=0)

    # Calibrate compression scale & RMS strictly on training split (zero leakage)
    span_train = raw_train[:, 0].real + raw_train[:, 1].real + raw_train[:, 2].real
    scale = float(np.median(span_train) / 3.0)
    comp_train_unscaled = compress_t3(raw_train, scale=scale, rms=1.0)
    rms = float(np.sqrt(np.mean(np.abs(comp_train_unscaled) ** 2)))

    train_x = torch.from_numpy((comp_train_unscaled / rms).astype(np.complex64))
    val_x = torch.from_numpy(compress_t3(raw_val, scale=scale, rms=rms))
    test_x = torch.from_numpy(compress_t3(raw_test, scale=scale, rms=rms))

    meta = dict(
        dataset="RADARSAT-2 San Francisco (C-band Full-Pol T3)",
        scene_shape=(SCENE_H, SCENE_W),
        cropped_shape=(n_tr * tile_size, n_tc * tile_size),
        tile_size=tile_size,
        patch_size=patch_size,
        channels=6,
        scale=scale,
        rms=rms,
        n_train=len(train_x),
        n_val=len(val_x),
        n_test=len(test_x),
        split_grid=split_grid,
    )
    return train_x, val_x, test_x, meta


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    train_x, val_x, test_x, meta = get_polsar_splits()
    print("=== PolSAR Splits Ready ===")
    for k, v in meta.items():
        if k != "split_grid":
            print(f"  {k}: {v}")

    # Verify lossless round-trip on test split
    raw_full = load_raw_t3()
    sample = raw_full[:, :256, :256]
    rec = decompress_t3(compress_t3(sample, meta["scale"], meta["rms"]), meta["scale"], meta["rms"])
    rel_err = np.linalg.norm(rec - sample) / np.linalg.norm(sample)
    _, _, z_orig = cloude_pottier_h_alpha(sample)
    _, _, z_rec = cloude_pottier_h_alpha(rec)
    rt_oa, rt_f1 = classification_oa_f1(z_rec, z_orig)
    print(f"\nRound-trip check: rel_err={rel_err:.2e} | H-alpha OA={rt_oa:.2f}% | F1={rt_f1:.2f}%")

    # Verify scattering balance across Train / Val / Test
    for name, tens in [("Train", train_x), ("Val", val_x), ("Test", test_x)]:
        phys = decompress_t3(tens.numpy(), meta["scale"], meta["rms"])
        H_m, A_m, Z_m = cloude_pottier_h_alpha(phys)
        low_pct = (H_m < 0.5).mean() * 100
        med_pct = ((H_m >= 0.5) & (H_m < 0.9)).mean() * 100
        high_pct = (H_m >= 0.9).mean() * 100
        print(f"  {name:5s} ({len(tens):4d} patches) | mean H={H_m.mean():.3f}, mean alpha={A_m.mean():.1f} deg | Low/Med/High H = {low_pct:.1f}%/{med_pct:.1f}%/{high_pct:.1f}%")

    # Generate Figure 1: Real San Francisco Pauli RGB + Spatial Split + Cloude-Pottier H-alpha Map
    plot_dir = Path("results/polsar_sf/plots")
    plot_dir.mkdir(parents=True, exist_ok=True)
    h_crop, w_crop = meta["cropped_shape"]
    raw_crop = raw_full[:, :h_crop, :w_crop]
    pauli_rgb, _ = t3_to_pauli_rgb(raw_crop)
    _, _, zones_full = cloude_pottier_h_alpha(raw_crop)

    # Upsample split_grid to pixel resolution for overlay
    ts = meta["tile_size"]
    split_pix = np.repeat(np.repeat(meta["split_grid"], ts, axis=0), ts, axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), dpi=180)
    axes[0].imshow(pauli_rgb)
    axes[0].set_title("RADARSAT-2 San Francisco\nPauli RGB (R:$T_{22}$, G:$T_{33}$, B:$T_{11}$)", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    # Overlay split map on darkened Pauli RGB
    overlay = pauli_rgb * 0.45
    colors = np.array([[0.15, 0.55, 0.95], [0.98, 0.72, 0.12], [0.90, 0.22, 0.28]], dtype=np.float32)
    overlay = np.clip(overlay + 0.55 * colors[split_pix], 0.0, 1.0)
    axes[1].imshow(overlay)
    # Draw macro-tile borders
    for r in range(0, h_crop + 1, ts):
        axes[1].axhline(r - 0.5, color="white", lw=0.4, alpha=0.5)
    for c in range(0, w_crop + 1, ts):
        axes[1].axvline(c - 0.5, color="white", lw=0.4, alpha=0.5)
    axes[1].set_title(f"Leak-Free 128×128 Macro-Tile Splits\nTrain:{meta['n_train']} | Val:{meta['n_val']} | Test:{meta['n_test']}", fontsize=10, fontweight="bold")
    axes[1].legend(
        handles=[
            Patch(facecolor=colors[0], label="Train (70%)"),
            Patch(facecolor=colors[1], label="Val (15%)"),
            Patch(facecolor=colors[2], label="Test (15%)"),
        ],
        loc="lower right", fontsize=8, framealpha=0.9,
    )
    axes[1].axis("off")

    zone_cmap = plt.cm.get_cmap("tab10", 8)
    im = axes[2].imshow(zones_full, cmap=zone_cmap, vmin=-0.5, vmax=7.5)
    axes[2].set_title("Cloude-Pottier $H-\\alpha$ Reference\n(8 Feasible Scattering Zones)", fontsize=10, fontweight="bold")
    axes[2].axis("off")
    cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, ticks=range(8))
    cbar.ax.set_yticklabels(["Z9 Surf-L", "Z8 Dip-L", "Z7 Dbl-L", "Z6 Surf-M", "Z5 Veg-M", "Z4 Mul-M", "Z2 Veg-H", "Z1 Mul-H"], fontsize=7.5)

    plt.tight_layout()
    out_png = plot_dir / "dataset_overview.png"
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {out_png}")
