"""Train the controlled 2-stage PolSAR benchmark suite on RADARSAT-2 San Francisco T3 data."""
import argparse
import math
import time
import traceback
from pathlib import Path

import torch

from src.metrics import complex_mse, dataset_mse
from src.polsar_data import get_polsar_splits
from src.polsar_models import ALL_VARIANTS, build_benchmark_model, count_model_params
from src.projection import ChebyPolyDec, MLPProjection, PolyDec
from src.utils import write_csv

PAIRED_LPS_VARIANTS = {"norm", "d1", "d2", "d3", "d4", "d6", "mlp", "d2_postlpf", "cheby_d2", "cheby_d3", "cheby_d4", "cheby_d6"}


def copy_shared_weights(ref: torch.nn.Module, model: torch.nn.Module) -> None:
    """Copy matching backbone & scorer weights from Norm reference into paired LPS variants."""
    ref_sd = ref.state_dict()
    mod_sd = model.state_dict()
    shared = {k: v for k, v in ref_sd.items() if k in mod_sd and mod_sd[k].shape == v.shape}
    model.load_state_dict(shared, strict=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=list(ALL_VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--base_channels", type=int, default=16)
    parser.add_argument("--tau_start", type=float, default=1.0)
    parser.add_argument("--tau_end", type=float, default=0.2)
    parser.add_argument("--tag", default="polsar_sf_60ep")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    variants = list(ALL_VARIANTS) if args.variants == ["all"] else args.variants
    for v in variants:
        if v not in ALL_VARIANTS:
            raise SystemExit(f"Unknown variant {v!r}. Valid: {ALL_VARIANTS}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_x, val_x, test_x, meta = get_polsar_splits()
    train_dev = train_x.to(device)
    val_dev = val_x.to(device)

    ckpt_dir = Path("checkpoints/polsar_sf") / args.tag
    res_dir = Path("results/polsar_sf") / args.tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    cfg = dict(
        dataset=meta["dataset"],
        channels=meta["channels"],
        patch_size=meta["patch_size"],
        tile_size=meta["tile_size"],
        scale=meta["scale"],
        rms=meta["rms"],
        n_train=meta["n_train"],
        n_val=meta["n_val"],
        n_test=meta["n_test"],
        base_channels=args.base_channels,
        epochs=args.epochs,
        batch=args.batch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        tau_start=args.tau_start,
        tau_end=args.tau_end,
    )
    print(f"Device: {device} | Dataset: {meta['dataset']} | Train/Val/Test: {len(train_x)}/{len(val_x)}/{len(test_x)}")
    print(f"Plan: {len(variants)} variants x {len(args.seeds)} seeds = {len(variants)*len(args.seeds)} runs ({args.epochs} epochs, batch={args.batch}, lr={args.lr})\n")

    curves, status = [], []
    for path in sorted(ckpt_dir.glob("*.pt")):
        old = torch.load(path, map_location="cpu", weights_only=True)
        if not args.overwrite:
            curves.extend(old["history"])
            status.append(dict(variant=old["variant"], seed=old["seed"], status="done", error=""))

    t_global = time.perf_counter()
    done_count = 0
    total_runs = len(variants) * len(args.seeds)

    for seed in args.seeds:
        torch.manual_seed(seed)
        ref_norm = build_benchmark_model("norm", in_channels=cfg["channels"], base_channels=args.base_channels, tau=args.tau_start)

        for variant in variants:
            done_count += 1
            name = f"{variant}_seed{seed}"
            ckpt_path = ckpt_dir / f"{name}.pt"
            if ckpt_path.exists() and not args.overwrite:
                print(f"  [{done_count:2d}/{total_runs}] [skip] {name}")
                continue

            curves = [r for r in curves if (r["variant"], r["seed"]) != (variant, seed)]
            status = [r for r in status if (r["variant"], r["seed"]) != (variant, seed)]
            try:
                torch.manual_seed(seed)
                model = build_benchmark_model(variant, in_channels=cfg["channels"], base_channels=args.base_channels, tau=args.tau_start)
                if variant in PAIRED_LPS_VARIANTS:
                    copy_shared_weights(ref_norm, model)
                model.to(device)
                total_p, proj_p = count_model_params(model)

                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

                torch.manual_seed(seed)
                if device == "cuda":
                    torch.cuda.manual_seed_all(seed)
                order = torch.Generator().manual_seed(seed)

                history = []
                best_val = float("inf")
                best_epoch = 0
                best_state = None

                for epoch in range(1, args.epochs + 1):
                    frac = (epoch - 1) / max(args.epochs - 1, 1)
                    tau = args.tau_start * ((args.tau_end / args.tau_start) ** frac)
                    model.set_tau(tau)

                    model.train()
                    if device == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()

                    perm = torch.randperm(len(train_dev), generator=order).to(device)
                    loss_sum = 0.0
                    proj_gnorms = []

                    for i in range(0, len(train_dev), args.batch):
                        x = train_dev[perm[i:i + args.batch]]
                        pred = model(x)
                        loss = complex_mse(pred, x)
                        if not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite loss at epoch {epoch}")
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

                        gn2 = 0.0
                        has_proj = False
                        for m in model.modules():
                            if isinstance(m, (PolyDec, ChebyPolyDec, MLPProjection)):
                                has_proj = True
                                for p in m.parameters():
                                    if p.grad is not None:
                                        gn2 += p.grad.detach().abs().square().sum().item()
                        if has_proj:
                            proj_gnorms.append(math.sqrt(gn2))

                        opt.step()
                        loss_sum += loss.item() * len(x)

                    sched.step()
                    if device == "cuda":
                        torch.cuda.synchronize()
                    sec = time.perf_counter() - t0

                    train_mse = loss_sum / len(train_dev)
                    val_mse = dataset_mse(model, val_dev, batch=args.batch)
                    if not (math.isfinite(train_mse) and math.isfinite(val_mse)):
                        raise RuntimeError(f"Non-finite MSE at epoch {epoch}")

                    history.append(dict(
                        variant=variant, seed=seed, epoch=epoch, tau=tau,
                        lr=opt.param_groups[0]["lr"], train_mse=train_mse,
                        val_mse=val_mse, seconds=sec,
                        proj_grad_norm=(sum(proj_gnorms) / len(proj_gnorms) if proj_gnorms else ""),
                    ))
                    if val_mse < best_val:
                        best_val = val_mse
                        best_epoch = epoch
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                tmp = ckpt_path.with_suffix(".tmp")
                torch.save(dict(
                    cfg=cfg, variant=variant, seed=seed, state=best_state, history=history,
                    best_epoch=best_epoch, best_val_mse=best_val, total_params=total_p,
                    proj_params=proj_p, device=device,
                ), tmp)
                tmp.replace(ckpt_path)
                curves.extend(history)
                status.append(dict(variant=variant, seed=seed, status="done", error=""))
                avg_sec = sum(r["seconds"] for r in history[1:]) / max(len(history) - 1, 1)
                elapsed_min = (time.perf_counter() - t_global) / 60.0
                print(f"  [{done_count:2d}/{total_runs}] [done] {name:20s} | best_val={best_val:.6f} @ ep {best_epoch:2d}/{args.epochs} | {avg_sec:.2f} s/ep | total {elapsed_min:.1f}m")
            except Exception as err:
                traceback.print_exc()
                status.append(dict(variant=variant, seed=seed, status="failed", error=str(err)))

            write_csv(res_dir / "training_curves.csv", curves)
            write_csv(res_dir / "status.csv", status)

    elapsed = (time.perf_counter() - t_global) / 60.0
    failed = [r for r in status if r["status"] != "done"]
    print(f"\nAll done in {elapsed:.1f} min ({len(status) - len(failed)} done, {len(failed)} failed).")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
