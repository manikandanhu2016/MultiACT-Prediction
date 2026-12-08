"""
MultiACT - evaluation (focal AGENT, Argoverse 1 leaderboard protocol).

--split val
    1. Official metrics on the FULL validation set with raw model outputs
       (these are the numbers to compare with papers).
    2. Post-hoc calibration, done without leakage: the validation set is split
       50/50 at random (seed 0). A probability temperature and a std scale
       are fitted on half A and reported on half B, next to the raw numbers
       on the same half B. The fitted values are saved to calibration.json
       for use on the test set.
    3. Optional DAC (--dac, needs the map) and plots (--visualize N).
    Outputs: metrics_val.json, coverage_val.csv, reliability_val.png, calibration.json

--split test
    Writes the EvalAI submission file (.h5) with world-coordinate top-6
    trajectories and probabilities, applying calibration.json if present.

Usage
-----
    python evaluate.py --config configs/multiact.yaml \
        --ckpt checkpoints/multiact_argoverse1.pt --split val --dac --visualize 12
    python evaluate.py --config configs/multiact.yaml \
        --ckpt checkpoints/multiact_argoverse1.pt --split test
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Ellipse
from torch.utils.data import DataLoader
from tqdm import tqdm

from multiact.config import load_config
from multiact.data import ArgoverseDataset, collate_fn, local_to_world, to_device
from multiact.metrics import (COVERAGE_LEVELS, FocalAccumulator, all_metrics, apply_temperature,
                                    drivable_area_compliance, fit_post_hoc_calibration, subset_arrays)
from multiact.utils import load_model

HEADLINE = ["minADE@6", "minFDE@6", "MR@6", "brier-minFDE@6", "p-minFDE@6", "brier-minADE@6",
            "minADE@1", "minFDE@1", "MR@1", "DAC@6", "mean_p_best@6", "categorical_NLL",
            "mode_ECE_FDE2", "endpoint_NLL_m", "trajectory_NLL_per_step_m",
            "endpoint_calibration_error", "trajectory_calibration_error",
            "endpoint_coverage_50", "endpoint_coverage_90", "trajectory_coverage_50", "trajectory_coverage_90"]


def build_model(cfg, ckpt_path, device, raw_weights=False):
    """Same as multiact.utils.load_model (kept under this name for the tools)."""
    return load_model(cfg, ckpt_path, device, raw_weights)


@torch.no_grad()
def run_model(model, loader, device, use_amp, keep_world=False):
    acc = FocalAccumulator(keep_world=keep_world)
    test_out = []
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for batch in tqdm(loader, desc="eval", ncols=100, mininterval=5.0):
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch)
        if bool(batch["has_future"].all()):
            acc.update(out, batch)
        else:
            for r in range(len(batch["seq_id"])):
                test_out.append((batch["seq_id"][r], batch["CITY_NAME"][r], batch["norm_params"][r],
                                 out["traj"][r, 0].float().cpu(), out["conf_logp"][r, 0].float().cpu()))
    return acc, test_out


def sorted_world_trajs(arr, temperature=1.0):
    """Top-K world trajectories per sequence, sorted by (calibrated) probability."""
    logp = apply_temperature(arr["logp"].double(), temperature)
    trajs, probs = [], []
    for i, npar in enumerate(arr["norm_params"]):
        order = np.argsort(-logp[i].numpy(), kind="stable")
        local = arr["pred"][i].double().numpy() / npar["scale"]
        trajs.append(local_to_world(local[order], npar))
        probs.append(logp[i].exp().numpy()[order])
    return trajs, probs


def plot_scenes(model, ds, device, indices, path, temperature=1.0, std_scale=1.0):
    with PdfPages(path) as pdf:
        for start in range(0, len(indices), 4):
            fig, axes = plt.subplots(2, 2, figsize=(14, 14))
            for ax, idx in zip(axes.flat, indices[start:start + 4]):
                item = ds[idx]
                batch = to_device(collate_fn([item]), device)
                with torch.no_grad():
                    out = model(batch)
                s = item["norm_params"]["scale"]
                for lane in item["lane_segs"].numpy():
                    pts = np.concatenate([lane[:, 0:2], lane[-1:, 2:4]]) * s
                    ax.plot(pts[:, 0], pts[:, 1], color="0.8", lw=0.8, zorder=0)
                am = item["agent_masks"].numpy()
                for a in np.flatnonzero(am)[1:]:
                    h = item["past_trajs"][a].numpy()
                    v = h[:, 4] > 0.5
                    ax.plot(h[v, 0] * s, h[v, 1] * s, color="0.55", lw=1)
                h = item["past_trajs"][0].numpy() * s
                ax.plot(h[:, 0], h[:, 1], "o-", color="tab:blue", ms=2, lw=2, label="focal history")
                if item["has_future"]:
                    g = item["fut_trajs"][0].numpy() * s
                    ax.plot(g[:, 0], g[:, 1], "-", color="tab:green", lw=3, label="ground truth")
                p = apply_temperature(out["conf_logp"][0, 0].float().cpu(), temperature).exp().numpy()
                tr = out["traj"][0, 0].float().cpu().numpy() * s
                std = np.exp(0.5 * out["traj_logvar"][0, 0, :, -1].float().cpu().numpy()) * s * std_scale
                for k in np.argsort(-p):
                    ax.plot(tr[k, :, 0], tr[k, :, 1], "-", color="tab:red", lw=0.8 + 3 * p[k], alpha=0.85)
                    ax.add_patch(Ellipse(tr[k, -1], 2 * std[k, 0], 2 * std[k, 1], fill=False,
                                         color="tab:red", alpha=0.5, lw=0.8))
                    ax.text(tr[k, -1, 0], tr[k, -1, 1], f"{p[k]:.2f}", fontsize=7)
                ax.set_title(f"seq {item['seq_id']} ({item['CITY_NAME']}) - focal frame [m]")
                ax.set_aspect("equal")
                ax.set_xlim(-30, 90)
                ax.set_ylim(-60, 60)
                ax.grid(alpha=0.3)
                ax.legend(loc="upper left", fontsize=7)
            fig.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close(fig)
    print(f"Saved plots: {path}")


def write_calibration_artifacts(extra_raw, extra_cal, out_dir):
    rows = []
    for a in COVERAGE_LEVELS:
        rows.append({"nominal": a,
                     "endpoint_raw": float(np.mean(extra_raw["u_endpoint"] <= a)),
                     "endpoint_calibrated": float(np.mean(extra_cal["u_endpoint"] <= a)),
                     "trajectory_raw": float(np.mean(extra_raw["u_steps"] <= a)),
                     "trajectory_calibrated": float(np.mean(extra_cal["u_steps"] <= a))})
    with open(os.path.join(out_dir, "coverage_val.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="ideal")
    for key, mk in (("endpoint_raw", "o--"), ("endpoint_calibrated", "o-"),
                    ("trajectory_raw", "s--"), ("trajectory_calibrated", "s-")):
        ax.plot([r["nominal"] for r in rows], [r[key] for r in rows], mk, label=key)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="nominal HPD coverage", ylabel="empirical coverage",
           title="Mixture uncertainty reliability (held-out half of val)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "reliability_val.png"), dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/multiact.yaml")
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--out-dir", default=None, help="default: folder of the checkpoint")
    ap.add_argument("--raw-weights", action="store_true", help="use non-EMA weights")
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--prob-objective", default="brier", choices=["brier", "nll"])
    ap.add_argument("--dac", action="store_true", help="drivable-area compliance (needs the map)")
    ap.add_argument("--visualize", type=int, default=0, help="number of scenes to plot")
    ap.add_argument("--max-scenes", type=int, default=None)
    ap.add_argument("--samples", type=int, default=1000, help="MC samples for HPD coverage")
    ap.add_argument("--submission-name", default="multiact_submission")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.override)
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(out_dir, exist_ok=True)
    model, mcfg = build_model(cfg, args.ckpt, device, args.raw_weights)
    use_amp = device.type == "cuda" and bool(cfg.eval.get("amp", True))

    ds = ArgoverseDataset(mcfg, args.split, max_scenes=args.max_scenes, subset_seed=0)
    loader = DataLoader(ds, batch_size=int(cfg.eval["batch_size"]), shuffle=False,
                        num_workers=int(cfg.train.get("num_workers", 4)), collate_fn=collate_fn)
    print(f"{args.split}: {len(ds)} scenes")
    acc, test_out = run_model(model, loader, device, use_amp, keep_world=args.dac)
    cal_path = os.path.join(out_dir, "calibration.json")

    if args.split == "test":
        cal = {"prob_temperature": 1.0}
        if os.path.isfile(cal_path):
            with open(cal_path) as f:
                cal = json.load(f)
            print(f"Applying calibration from {cal_path}: {cal}")
        else:
            print("No calibration.json found - writing raw probabilities")
        data, probs = {}, {}
        for seq_id, city, npar, traj, logp in test_out:
            lp = apply_temperature(logp.double(), cal.get("prob_temperature", 1.0))
            order = np.argsort(-lp.numpy(), kind="stable")[:6]
            data[int(seq_id)] = local_to_world(traj.double().numpy()[order], npar)
            probs[int(seq_id)] = lp.exp().numpy()[order].tolist()
        try:
            from argoverse.evaluation.competition_util import generate_forecasting_h5
        except ImportError as e:
            raise ImportError("argoverse-api is required to write the official .h5 submission") from e
        generate_forecasting_h5(data, out_dir, filename=args.submission_name, probabilities=probs)
        print(f"Wrote {len(data)} sequences to {os.path.join(out_dir, args.submission_name + '.h5')}")
        return {"num_sequences": len(data)}

    arr = acc.arrays()
    K = model.K
    # per-scene predictions for paired statistics (tools/bootstrap_compare.py)
    np.savez_compressed(os.path.join(out_dir, "predictions_val.npz"), pred=arr["pred"].numpy(),
                        gt=arr["gt"].numpy(), logp=arr["logp"].numpy(),
                        seq_ids=np.asarray(arr["seq_ids"], dtype=np.int64))
    results = {}
    raw_full, _ = all_metrics(arr, (1, K), n_samples=args.samples)
    raw_full.update(acc.neighbour_metrics())
    if args.dac:
        from multiact.utils import get_avm
        avm = get_avm(cfg.data["root"])
        trajs, _ = sorted_world_trajs(arr)
        raw_full["DAC@6"] = drivable_area_compliance(trajs, arr["cities"], avm, 6)
    results["full_val_raw"] = raw_full

    temperature, std_scale = 1.0, 1.0
    if not args.no_calibrate:
        n = arr["pred"].shape[0]
        perm = np.random.RandomState(0).permutation(n)
        a_idx, b_idx = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])
        fit = fit_post_hoc_calibration(subset_arrays(arr, a_idx), args.prob_objective)
        temperature, std_scale = fit["prob_temperature"], fit["std_scale"]
        b = subset_arrays(arr, b_idx)
        raw_b, extra_raw = all_metrics(b, (1, K), n_samples=args.samples)
        cal_b, extra_cal = all_metrics(b, (1, K), temperature, std_scale, n_samples=args.samples)
        results.update({"calibration_fit_on_half_A": fit, "half_B_raw": raw_b, "half_B_calibrated": cal_b})
        with open(cal_path, "w") as f:
            json.dump(fit, f, indent=2)
        write_calibration_artifacts(extra_raw, extra_cal, out_dir)

    with open(os.path.join(out_dir, "metrics_val.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 86)
    print("Focal-AGENT results (Argoverse-1 leaderboard protocol)")
    cols = [c for c in ("full_val_raw", "half_B_raw", "half_B_calibrated") if c in results]
    print(f"{'metric':<32}" + "".join(f"{c:>18}" for c in cols))
    print("-" * 86)
    for k in HEADLINE:
        if any(k in results[c] for c in cols):
            print(f"{k:<32}" + "".join(f"{results[c][k]:>18.4f}" if k in results[c] else f"{'-':>18}" for c in cols))
    print("-" * 86)
    for k, v in raw_full.items():
        if k.startswith("aux_"):
            print(f"{k:<32}{v:>18.4f}" if isinstance(v, float) else f"{k:<32}{v:>18}")
    if not args.no_calibrate:
        print(f"Calibration: prob_temperature={temperature:.3f}, std_scale={std_scale:.3f} -> {cal_path}")
    print(f"Saved: {os.path.join(out_dir, 'metrics_val.json')}")

    if args.visualize:
        idx = np.linspace(0, len(ds) - 1, args.visualize).astype(int).tolist()
        plot_scenes(model, ds, device, idx, os.path.join(out_dir, "predictions_val.pdf"), temperature, std_scale)
    return results


if __name__ == "__main__":
    main()
