"""
MultiACT - training.
  * AdamW, linear warm-up + cosine decay stepped every optimizer step
  * bf16 autocast on GPUs that support it (no loss scaling needed), fp16 +
    GradScaler otherwise
  * gradient accumulation, gradient clipping, EMA weights (validated + saved)
  * focal-AGENT validation with the exact Argoverse-1 leaderboard metrics
    plus calibration diagnostics; best checkpoint by train.primary_metric
  * resume, config overrides, data subsets

Usage
-----
    python train.py --config configs/multiact.yaml
    python train.py --config configs/multiact.yaml --override train.lr=3e-4 --run-dir runs/exp1
    python train.py --config configs/multiact.yaml --resume runs/exp1/last.pt
"""

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from multiact.config import load_config
from multiact.data import ArgoverseDataset, collate_fn, to_device
from multiact.metrics import FocalAccumulator, all_metrics
from multiact.model import MultiACT
from multiact.utils import seed_everything


class TeeLogger:
    """Mirror stdout into a log file (tqdm carriage-return lines are skipped)."""

    def __init__(self, path):
        self.terminal, self.f = sys.stdout, open(path, "a", encoding="utf-8")

    def write(self, msg):
        self.terminal.write(msg)
        if "\r" not in msg:
            self.f.write(msg)
            self.f.flush()

    def flush(self):
        self.terminal.flush()
        self.f.flush()


class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.module = copy.deepcopy(model).eval()
        self.decay = float(decay)
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        src = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.is_floating_point():
                v.mul_(self.decay).add_(src[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(src[k])


def amp_settings(cfg, device):
    if device.type != "cuda" or not bool(cfg.train.get("amp", True)):
        return False, torch.float32
    want = str(cfg.train.get("amp_dtype", "bf16")).lower()
    if want == "bf16" and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def make_scheduler(optim, cfg, steps_per_epoch, epochs):
    total = max(1, steps_per_epoch * epochs)
    warm = int(round(float(cfg.train.get("warmup_epochs", 1)) * steps_per_epoch))
    min_ratio = float(cfg.train.get("min_lr_ratio", 0.01))

    def f(step):
        if warm > 0 and step < warm:
            return 0.05 + 0.95 * step / warm
        prog = min(1.0, (step - warm) / max(1, total - warm))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optim, f)


@torch.no_grad()
def validate(model, loader, device, use_amp, amp_dtype, n_samples, with_calibration):
    model.eval()
    acc = FocalAccumulator()
    for batch in tqdm(loader, desc="val", ncols=100, mininterval=5.0):
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch)
        acc.update(out, batch)
    metrics, _ = all_metrics(acc.arrays(), (1, model.K), with_calibration=with_calibration,
                             n_samples=n_samples)
    metrics.update(acc.neighbour_metrics())
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/multiact.yaml")
    ap.add_argument("--override", nargs="*", default=[], help="dotted.key=value pairs")
    ap.add_argument("--run-dir", default=None, help="overrides train.ckpt_dir")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--train-fraction", type=float, default=None)
    ap.add_argument("--val-max-scenes", type=int, default=None)
    ap.add_argument("--max-steps-per-epoch", type=int, default=None, help="debug / smoke tests")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-ckpt", default=None,
                    help="start from these weights (EMA if present) with a fresh optimizer/schedule (fine-tuning)")
    ap.add_argument("--train-only", nargs="*", default=None,
                    help="parameter-name prefixes to train; everything else is frozen (e.g. cls_head)")
    ap.add_argument("--summary-json", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.override)
    if args.run_dir:
        cfg.train["ckpt_dir"] = args.run_dir
    if args.epochs:
        cfg.train["epochs"] = args.epochs
    seed_everything(int(cfg.seed), deterministic=False)
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_dir = cfg.train["ckpt_dir"]
    os.makedirs(run_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    old_stdout = sys.stdout
    sys.stdout = TeeLogger(os.path.join(run_dir, f"training_log_{stamp}.txt"))
    with open(os.path.join(run_dir, "config_used.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    print(f"Run dir: {run_dir}\nOverrides: {args.override}")

    tr_frac = args.train_fraction if args.train_fraction is not None else float(cfg.train.get("train_fraction", 1.0))
    val_max = args.val_max_scenes if args.val_max_scenes is not None else cfg.train.get("val_max_scenes")
    train_ds = ArgoverseDataset(cfg, "train", subset_fraction=tr_frac, subset_seed=int(cfg.seed))
    val_ds = ArgoverseDataset(cfg, "val", max_scenes=val_max, subset_seed=123)
    nw = int(cfg.train.get("num_workers", 4))
    train_loader = DataLoader(train_ds, batch_size=int(cfg.train["batch_size"]), shuffle=True, num_workers=nw,
                              collate_fn=collate_fn, pin_memory=device.type == "cuda",
                              drop_last=True, persistent_workers=nw > 0)
    val_loader = DataLoader(val_ds, batch_size=int(cfg.eval["batch_size"]), shuffle=False, num_workers=nw,
                            collate_fn=collate_fn, pin_memory=device.type == "cuda",
                            persistent_workers=nw > 0)
    print(f"train scenes: {len(train_ds)}  val scenes: {len(val_ds)}  device: {device}")

    model = MultiACT(cfg).to(device)
    if args.init_ckpt:
        ck0 = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        state0 = ck0.get("ema_model_state_dict") or ck0["model_state_dict"]
        model.load_state_dict(state0, strict=True)
        print(f"Initialised weights from {args.init_ckpt} (epoch {ck0.get('epoch')})")
    if args.train_only:
        n_train = 0
        for n, p in model.named_parameters():
            p.requires_grad_(any(n.startswith(pref) for pref in args.train_only))
            n_train += p.numel() if p.requires_grad else 0
        if n_train == 0:
            raise ValueError(f"--train-only {args.train_only} matched no parameters")
        print(f"Training only {args.train_only}: {n_train:,} trainable parameters (rest frozen)")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")
    for name, mod in model.named_children():
        print(f"  {name}: {sum(p.numel() for p in mod.parameters()):,}")

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or "norm" in n or "emb" in n else decay).append(p)
    optim = torch.optim.AdamW([{"params": decay, "weight_decay": float(cfg.train["weight_decay"])},
                               {"params": no_decay, "weight_decay": 0.0}], lr=float(cfg.train["lr"]))
    accum = max(1, int(cfg.train.get("gradient_accumulation_steps", 1)))
    steps_per_epoch = len(train_loader)
    if args.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    epochs = int(cfg.train["epochs"])
    sched = make_scheduler(optim, cfg, math.ceil(steps_per_epoch / accum), epochs)
    use_amp, amp_dtype = amp_settings(cfg, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    ema = ModelEMA(model, cfg.ema.get("decay", 0.999)) if cfg.ema.get("enabled", True) else None
    print(f"AMP: {use_amp} ({amp_dtype}), effective batch: {int(cfg.train['batch_size']) * accum}")

    primary = str(cfg.train.get("primary_metric", "brier-minFDE@6"))
    best, start_epoch, history = float("inf"), 1, []
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optim.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        if ema is not None and ck.get("ema_model_state_dict"):
            ema.module.load_state_dict(ck["ema_model_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best = float(ck.get("best_metric", best))
        print(f"Resumed from {args.resume} at epoch {start_epoch}, best {primary}={best:.4f}")

    def save(path, epoch, metrics=None):
        ck = {"epoch": epoch, "model_state_dict": model.state_dict(),
              "optimizer_state_dict": optim.state_dict(), "scheduler_state_dict": sched.state_dict(),
              "ema_model_state_dict": ema.module.state_dict() if ema is not None else None,
              "val_metrics": metrics, "best_metric": best, "config": cfg.to_dict()}
        torch.save(ck, path + ".tmp")
        os.replace(path + ".tmp", path)

    csv_path = os.path.join(run_dir, f"training_metrics_{stamp}.csv")
    csv_fields = None
    skipped_total = 0
    for epoch in range(start_epoch, epochs + 1):
        model.set_epoch(epoch)
        model.train()
        t0 = time.time()
        sums, count, skipped = {}, 0, 0
        optim.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, total=steps_per_epoch, desc=f"Epoch {epoch}/{epochs}", ncols=120,
                    mininterval=10.0)
        for it, batch in enumerate(pbar):
            if it >= steps_per_epoch:
                break
            batch = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(batch)
            loss = model.loss(out, batch)
            if not torch.isfinite(loss):
                skipped += 1
                optim.zero_grad(set_to_none=True)
                if skipped > 20:
                    raise FloatingPointError("More than 20 non-finite losses in one epoch")
                continue
            scaler.scale(loss / accum).backward()
            if (it + 1) % accum == 0 or (it + 1) == steps_per_epoch:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train["grad_clip"]))
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)
                sched.step()
                if ema is not None:
                    ema.update(model)
            count += 1
            sums["loss"] = sums.get("loss", 0.0) + float(loss.detach())
            for k, v in model._last_loss_terms.items():
                sums[k] = sums.get(k, 0.0) + v
            if it % 50 == 0:
                pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{sched.get_last_lr()[0]:.2e}")
        skipped_total += skipped
        avg = {k: v / max(count, 1) for k, v in sums.items()}
        print(f"[epoch {epoch}] " + " ".join(f"{k}={v:.4f}" for k, v in avg.items())
              + f" skipped={skipped} time={(time.time() - t0) / 60:.1f}min")

        if epoch % int(cfg.train.get("val_every", 1)) == 0 or epoch == epochs:
            eval_model = ema.module if ema is not None else model
            m = validate(eval_model, val_loader, device, use_amp, amp_dtype,
                         n_samples=int(cfg.eval.get("train_val_samples", 300)),
                         with_calibration=bool(cfg.eval.get("train_val_calibration", True)))
            cur = m[primary]
            print(f"[epoch {epoch}] val {primary}={cur:.4f}")
            for k in ("minADE@6", "minFDE@6", "MR@6", "brier-minFDE@6", "minADE@1", "minFDE@1",
                      "mean_p_best@6", "categorical_NLL", "mode_ECE_FDE2",
                      "endpoint_calibration_error", "trajectory_calibration_error", "endpoint_NLL_m"):
                if k in m:
                    print(f"   {k}={m[k]:.4f}")
            improved = cur < best
            if improved:
                best = cur
            if improved:
                save(os.path.join(run_dir, "best_model_checkpoint.pt"), epoch, m)
                print(f"* NEW BEST {primary}={best:.4f}")
            row = {"epoch": epoch, **{f"train_{k}": round(v, 6) for k, v in avg.items()},
                   **{k: round(v, 6) if isinstance(v, float) else v for k, v in m.items()}}
            history.append(row)
            if csv_fields is None:
                csv_fields = list(row.keys())
                with open(csv_path, "w", newline="") as f:
                    csv.DictWriter(f, csv_fields, extrasaction="ignore").writeheader()
            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, csv_fields, extrasaction="ignore").writerow(row)
        save(os.path.join(run_dir, "last.pt"), epoch, history[-1] if history else None)  # resume point, every epoch
        if int(cfg.train.get("save_every", 0)) and epoch % int(cfg.train["save_every"]) == 0:
            save(os.path.join(run_dir, f"epoch_{epoch}.pt"), epoch)

    summary = {"best_" + primary: best, "primary_metric": primary, "epochs": epochs,
               "overrides": args.override, "skipped_batches": skipped_total,
               "last_val": history[-1] if history else None}
    with open(args.summary_json or os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Training finished. Best {primary} = {best:.4f}")
    sys.stdout = old_stdout
    return summary


if __name__ == "__main__":
    main()
