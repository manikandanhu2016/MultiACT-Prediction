"""Inference-only sensitivity analysis of a trained MultiACT model (Argoverse 1.1 validation, focal agents).
No training: the trained checkpoint is evaluated under controlled changes of its inputs and inference settings.

Studies (each row is one full pass over the validation set, except the sigma-scale study, which reuses the clean pass):
  sigma_scale   scale s of the predicted standard deviations, s in {0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5}
                -> coverage of the 50/90/95 % endpoint regions and the calibration errors
  obs_noise     Gaussian noise (sd 0.05, 0.1, 0.2, 0.3, 0.5 m) added to every observed position of every agent,
                as tracking jitter; displacement channels are recomputed from the noisy positions
  obs_dropout   each observed step before the last one is dropped with probability 0.1, 0.2, 0.3, 0.5
                (as missed detections); the current position is always kept
  short_history only the last 1.0 s or 0.5 s of the 2 s history is observed (as newly initialised tracks)
  k_agents      agent neighbours per token at inference: 4, 8, 16 (trained), 32
  k_lanes       lane neighbours per token at inference: 8, 16, 32 (trained), 64
  refine_lanes  lanes per refinement anchor at inference: 2, 4, 8 (trained), 16
The ground-truth futures are never modified. Noise is drawn with a fixed seed.

Usage (one GPU, about 1-2 min per pass on an RTX 3060):
    python tools/sensitivity_inference.py --config configs/multiact.yaml \
        --ckpt checkpoints/multiact_argoverse1.pt --out-dir runs/sensitivity
    add --studies obs_noise sigma_scale to run a subset, --max-scenes 5000 for a quick check.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiact.config import load_config                                   # noqa: E402
from multiact.data import ArgoverseDataset, collate_fn, to_device          # noqa: E402
from multiact.metrics import FocalAccumulator, all_metrics, calibration_metrics  # noqa: E402
from multiact.utils import load_model                                       # noqa: E402

ALL = ["sigma_scale", "obs_noise", "obs_dropout", "short_history", "k_agents", "k_lanes", "refine_lanes"]


def perturb(batch, kind, value, gen):
    """Return a copy of the batch with perturbed observed histories (positions are normalised by `scale`)."""
    if kind is None:
        return batch
    b = dict(batch)
    past = batch["past_trajs"].clone()                       # [B,A,T,5]: x, y (normalised), dx, dy (m), valid
    s = batch["scale"].float().view(-1, 1, 1, 1)
    pos, valid = past[..., 0:2], past[..., 4:5] > 0.5
    T = past.shape[2]
    if kind == "obs_noise":
        noise = torch.randn(pos.shape, generator=gen, device="cpu").to(pos.device) * float(value)
        pos = (pos + noise / s) * valid
    elif kind == "obs_dropout":
        drop = torch.rand(valid.shape, generator=gen, device="cpu").to(valid.device) < float(value)
        drop[:, :, T - 1] = False
        valid = valid & ~drop
        pos = pos * valid
    elif kind == "short_history":
        keep = int(round(float(value) * 10))
        mask = torch.zeros_like(valid)
        mask[:, :, T - keep:] = True
        valid = valid & mask
        pos = pos * valid
    step_ok = (valid[:, :, 1:] & valid[:, :, :-1]).float()
    delta = torch.zeros_like(pos)
    delta[:, :, 1:] = (pos[:, :, 1:] - pos[:, :, :-1]) * step_ok * s
    past = torch.cat([pos, delta, valid.float()], dim=-1)
    b["past_trajs"] = past
    return b


@torch.no_grad()
def run(model, loader, device, use_amp, kind=None, value=None, seed=0):
    acc = FocalAccumulator()
    gen = torch.Generator().manual_seed(seed)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    for batch in tqdm(loader, desc=f"{kind or 'clean'} {value if value is not None else ''}", ncols=100, mininterval=5.0):
        batch = to_device(batch, device)
        batch = perturb(batch, kind, value, gen)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch)
        acc.update(out, batch)
    return acc.arrays()


def summary(arr, n_samples):
    res, _ = all_metrics(arr, (1, 6), n_samples=n_samples)
    keys = ["minADE@6", "minFDE@6", "MR@6", "brier-minFDE@6", "minFDE@1", "MR@1", "mode_ECE_FDE2",
            "endpoint_coverage_50", "endpoint_coverage_90", "endpoint_calibration_error", "trajectory_calibration_error"]
    return {k: res[k] for k in keys if k in res}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/multiact.yaml")
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="runs/sensitivity")
    ap.add_argument("--studies", nargs="*", default=ALL, choices=ALL)
    ap.add_argument("--max-scenes", type=int, default=None)
    ap.add_argument("--samples", type=int, default=300, help="MC samples for the coverage of the uncertainty regions")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = load_config(args.config, args.override)
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    model, mcfg = load_model(cfg, args.ckpt, device)
    use_amp = device.type == "cuda" and bool(cfg.eval.get("amp", True))
    ds = ArgoverseDataset(mcfg, "val", max_scenes=args.max_scenes, subset_seed=0)
    loader = DataLoader(ds, batch_size=int(cfg.eval["batch_size"]), shuffle=False,
                        num_workers=int(cfg.train.get("num_workers", 4)), collate_fn=collate_fn)
    trained = {"k_agents": model.k_agents, "k_lanes": model.k_lanes, "refine_lanes": model.ref_k}
    rows = []

    def add(study, value, m):
        row = {"study": study, "value": value, **m}
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        with open(os.path.join(args.out_dir, "sensitivity_inference.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: (k not in ("study", "value"), k)))
            w.writeheader()
            w.writerows(rows)

    clean = run(model, loader, device, use_amp)
    add("clean", "-", summary(clean, args.samples))

    if "sigma_scale" in args.studies:
        for sc in (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5):
            cal, _ = calibration_metrics(clean["pred"], clean["gt"], clean["logp"], clean["logvar"], std_scale=sc,
                                         n_samples=args.samples)
            add("sigma_scale", sc, {k: cal[k] for k in ("endpoint_coverage_50", "endpoint_coverage_90", "endpoint_coverage_95",
                                                         "endpoint_calibration_error", "trajectory_calibration_error", "endpoint_NLL_m")})
    for study, values in (("obs_noise", (0.05, 0.1, 0.2, 0.3, 0.5)), ("obs_dropout", (0.1, 0.2, 0.3, 0.5)),
                          ("short_history", (1.0, 0.5))):
        if study in args.studies:
            for v in values:
                add(study, v, summary(run(model, loader, device, use_amp, study, v), args.samples))
    for study, attr, values in (("k_agents", "k_agents", (4, 8, 16, 32)), ("k_lanes", "k_lanes", (8, 16, 32, 64)),
                                ("refine_lanes", "ref_k", (2, 4, 8, 16))):
        if study in args.studies:
            for v in values:
                setattr(model, attr, v)
                add(study, v, summary(run(model, loader, device, use_amp), args.samples))
            setattr(model, attr, trained[study])
    with open(os.path.join(args.out_dir, "sensitivity_inference.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("Saved", os.path.join(args.out_dir, "sensitivity_inference.csv"))


if __name__ == "__main__":
    main()
