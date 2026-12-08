"""
MultiACT - evaluation metrics.

Evaluation exactly as the Argoverse 1 leaderboard (argoverse-api
evaluation/eval_forecasting.py), computed for the focal AGENT only:

  1. sort modes by probability (stable), keep the top K, renormalize p
  2. best mode = first argmin of FDE among the K kept modes
  3. minADE = ADE of that SAME mode, minFDE = its FDE, MR = minFDE > 2 m
  4. p-minADE/p-minFDE add min(-log p_best, -log 0.05);
     brier-minADE/brier-minFDE add (1 - p_best)^2;
     p-MR = 1 if missed else 1 - p_best
  5. averages are per-sequence means over the whole split
  6. DAC (drivable-area compliance) of the top-K trajectories (needs the map)

Everything is computed from a FocalAccumulator that stores, per focal
sequence, the predictions in metres (focal frame - distances are invariant to
the rotation/translation, so no world-coordinate precision issues), the mode
log-probabilities and the per-step log-variances. Metrics are therefore exact
global per-sequence means (no batch-averaging bias) and can be recomputed for
any probability temperature / std scale without re-running the model.

Uncertainty calibration (beyond the leaderboard)
  * mixture HPD coverage: fraction of ground-truth points inside the
    alpha-highest-density region of the full K-mode Gaussian mixture, for
    the endpoint and for per-timestep marginals (t = 1 s, 2 s, 3 s);
    perfect calibration => coverage(alpha) = alpha for every alpha
  * mixture NLL in metres (endpoint 2-D; trajectory per-step average)
  * mode ECE: top-probability confidence vs "top mode FDE <= 2 m"
  * post-hoc calibration: a probability temperature and a std scale fitted
    on a calibration split, applied unchanged to the evaluation split
"""

import math

import numpy as np
import torch

LOW_PROB_THRESHOLD_FOR_METRICS = 0.05
MISS_THRESHOLD = 2.0
COVERAGE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
TYPE_NAMES = ["AGENT", "AV", "OTHERS"]


# =========================================================================
# Accumulation
# =========================================================================
class FocalAccumulator:
    """Collects focal-agent predictions (metres, focal frame) over a split."""

    def __init__(self, keep_world=False):
        self.keep_world = keep_world
        self.pred, self.gt, self.logp, self.logvar = [], [], [], []
        self.seq_ids, self.cities, self.norm_params = [], [], []
        self.nb = {t: {"ade": [], "fde": []} for t in TYPE_NAMES[1:]}

    @torch.no_grad()
    def update(self, out, batch):
        types = batch["agent_types"]
        agent_masks = batch["agent_masks"].bool()
        target = agent_masks & batch["target_masks"].bool()
        has_future = batch.get("has_future", torch.ones_like(agent_masks[:, 0]))
        focal = target[:, 0] & (types[:, 0] == 0) & has_future.bool()
        if not bool((types[:, 0][agent_masks[:, 0]] == 0).all()):
            raise ValueError("Slot 0 must hold the focal AGENT in every scene")
        s = batch["scale"].float().to(out["traj"].device).view(-1, 1, 1, 1)

        rows = focal.nonzero(as_tuple=True)[0]
        if rows.numel():
            self.pred.append((out["traj"][rows, 0].float() * s[rows]).cpu())
            self.gt.append((batch["fut_trajs"][rows, 0].float() * s[rows, 0]).cpu())
            self.logp.append(out["conf_logp"][rows, 0].float().cpu())
            self.logvar.append((out["traj_logvar"][rows, 0].float() + 2 * torch.log(s[rows])).cpu())
            for r in rows.tolist():
                self.seq_ids.append(batch["seq_id"][r])
                self.cities.append(batch["CITY_NAME"][r])
                if self.keep_world:
                    self.norm_params.append(batch["norm_params"][r])

        # auxiliary neighbour metrics (K=6, FDE-best mode), not leaderboard
        nb = target.clone()
        nb[:, 0] = False
        nb &= has_future.bool().unsqueeze(1)
        bi, ai = nb.nonzero(as_tuple=True)
        if bi.numel():
            p = out["traj"][bi, ai].float() * s[bi]
            g = batch["fut_trajs"][bi, ai].float() * s[bi, 0]
            e = torch.linalg.vector_norm(p - g.unsqueeze(1), dim=-1)
            fde, k = e[..., -1].min(-1)
            ade = e.mean(-1).gather(-1, k.unsqueeze(-1)).squeeze(-1)
            for t_id, name in ((1, "AV"), (2, "OTHERS")):
                m = types[bi, ai] == t_id
                self.nb[name]["ade"].append(ade[m].cpu())
                self.nb[name]["fde"].append(fde[m].cpu())

    def arrays(self):
        if not self.pred:
            raise RuntimeError("No focal agents were accumulated")
        return {"pred": torch.cat(self.pred), "gt": torch.cat(self.gt),
                "logp": torch.cat(self.logp), "logvar": torch.cat(self.logvar),
                "seq_ids": list(self.seq_ids), "cities": list(self.cities),
                "norm_params": list(self.norm_params)}

    def neighbour_metrics(self):
        out = {}
        for name, d in self.nb.items():
            if d["ade"] and sum(x.numel() for x in d["ade"]):
                ade, fde = torch.cat(d["ade"]), torch.cat(d["fde"])
                out[f"aux_{name}_minADE@6"] = float(ade.mean())
                out[f"aux_{name}_minFDE@6"] = float(fde.mean())
                out[f"aux_{name}_MR@6"] = float((fde > MISS_THRESHOLD).float().mean())
                out[f"aux_{name}_count"] = int(ade.numel())
        return out


def subset_arrays(arr, idx):
    idx_t = torch.as_tensor(idx, dtype=torch.long)
    out = {k: arr[k][idx_t] for k in ("pred", "gt", "logp", "logvar")}
    for k in ("seq_ids", "cities", "norm_params"):
        out[k] = [arr[k][i] for i in idx] if arr[k] else []
    return out


def apply_temperature(logp, temperature):
    return torch.log_softmax(logp / float(temperature), dim=-1)


# =========================================================================
# Official Argoverse 1 leaderboard metrics
# =========================================================================
def leaderboard_metrics(pred, gt, logp, k_list=(1, 6), temperature=1.0, miss_threshold=MISS_THRESHOLD):
    """pred [N,M,T,2] m, gt [N,T,2] m, logp [N,M]. Returns official AV1 metrics."""
    logp = apply_temperature(logp.double(), temperature)
    prob = logp.exp()
    pred, gt = pred.double(), gt.double()
    N, M = prob.shape
    order = torch.from_numpy(np.argsort(-prob.numpy(), axis=-1, kind="stable"))
    rows = torch.arange(N)
    res = {}
    for K in k_list:
        K = min(int(K), M)
        idx = order[:, :K]
        p = prob.gather(1, idx)
        p = p / p.sum(-1, keepdim=True)
        tr = pred[rows[:, None], idx]                                  # [N,K,T,2]
        disp = torch.linalg.vector_norm(tr - gt[:, None], dim=-1)    # [N,K,T]
        fde_all = disp[..., -1]
        best = torch.from_numpy(np.argmin(fde_all.numpy(), axis=-1))  # first min, like the official loop
        fde = fde_all[rows, best]
        ade = disp.mean(-1)[rows, best]
        pb = p[rows, best]
        miss = (fde > miss_threshold).double()
        nlog = torch.minimum(-torch.log(pb), torch.full_like(pb, -math.log(LOW_PROB_THRESHOLD_FOR_METRICS)))
        res[f"minADE@{K}"] = float(ade.mean())
        res[f"minFDE@{K}"] = float(fde.mean())
        res[f"MR@{K}"] = float(miss.mean())
        res[f"p-minADE@{K}"] = float((nlog + ade).mean())
        res[f"p-minFDE@{K}"] = float((nlog + fde).mean())
        res[f"brier-minADE@{K}"] = float(((1 - pb) ** 2 + ade).mean())
        res[f"brier-minFDE@{K}"] = float(((1 - pb) ** 2 + fde).mean())
        res[f"p-MR@{K}"] = float(torch.where(fde > miss_threshold, torch.ones_like(pb), 1 - pb).mean())
        res[f"mean_p_best@{K}"] = float(pb.mean())
    return res


def mode_probability_metrics(pred, gt, logp, temperature=1.0, n_bins=10):
    """Categorical NLL/Brier of the FDE-best mode and ECE of the top mode."""
    logp = apply_temperature(logp.double(), temperature)
    prob = logp.exp()
    fde = torch.linalg.vector_norm(pred[:, :, -1].double() - gt[:, None, -1].double(), dim=-1)
    best = torch.from_numpy(np.argmin(fde.numpy(), axis=-1))
    rows = torch.arange(len(best))
    onehot = torch.nn.functional.one_hot(best, prob.shape[1]).double()
    conf, top = prob.max(-1)
    correct = (fde[rows, top] <= MISS_THRESHOLD).double()
    edges = torch.linspace(0, 1, n_bins + 1, dtype=torch.float64)
    ece = 0.0
    for b in range(n_bins):
        hi_ok = conf <= edges[b + 1] if b == n_bins - 1 else conf < edges[b + 1]
        m = (conf >= edges[b]) & hi_ok
        if m.any():
            ece += float(m.double().mean() * (conf[m].mean() - correct[m].mean()).abs())
    return {"categorical_NLL": float(-logp[rows, best].mean()),
            "categorical_Brier": float(((prob - onehot) ** 2).sum(-1).mean()),
            "mode_ECE_FDE2": ece,
            "top_mode_hit_rate": float(correct.mean())}


# =========================================================================
# Uncertainty calibration (Gaussian mixture, metres)
# =========================================================================
def _mixture_logpdf(x, mu, logvar, logw):
    """x [n,S,2], mu/logvar [n,K,2], logw [n,K] -> log density [n,S]."""
    diff = x[:, :, None, :] - mu[:, None]
    comp = -0.5 * (math.log(2 * math.pi) * 2 + logvar.sum(-1)[:, None]
                   + (diff.square() * torch.exp(-logvar)[:, None]).sum(-1))
    return torch.logsumexp(logw[:, None] + comp, dim=-1)


def hpd_ranks(mu, logvar, logw, target, n_samples=1000, generator=None, chunk=256):
    """u = P_mixture(f(X) > f(target)); target inside alpha-HPD region iff u <= alpha."""
    out = []
    mu, logvar, logw, target = mu.float(), logvar.float(), logw.float(), target.float()
    for s in range(0, mu.shape[0], chunk):
        m, lv, lw, tg = mu[s:s + chunk], logvar[s:s + chunk], logw[s:s + chunk], target[s:s + chunk]
        n, K, _ = m.shape
        comp = torch.multinomial(lw.exp(), n_samples, replacement=True, generator=generator)   # [n,S]
        r = torch.arange(n)[:, None]
        eps = torch.randn(n, n_samples, 2, generator=generator, dtype=m.dtype)
        x = m[r, comp] + eps * torch.exp(0.5 * lv[r, comp])
        lf_x = _mixture_logpdf(x, m, lv, lw)
        lf_t = _mixture_logpdf(tg[:, None], m, lv, lw)
        out.append((lf_x > lf_t).double().mean(-1))
    return torch.cat(out)


def calibration_metrics(pred, gt, logp, logvar, temperature=1.0, std_scale=1.0, n_samples=1000,
                        timesteps=(9, 19, 29), seed=0, levels=COVERAGE_LEVELS):
    gen = torch.Generator().manual_seed(seed)
    logw = apply_temperature(logp.double(), temperature)
    lv = logvar.double() + 2 * math.log(float(std_scale))
    mu, g = pred.double(), gt.double()
    T = mu.shape[2]

    u_end = hpd_ranks(mu[:, :, -1], lv[:, :, -1], logw, g[:, -1], n_samples, gen)
    u_steps = torch.stack([hpd_ranks(mu[:, :, t], lv[:, :, t], logw, g[:, t], n_samples, gen)
                           for t in timesteps], dim=1)
    res = {}
    for a in levels:
        res[f"endpoint_coverage_{int(round(a * 100))}"] = float((u_end <= a).double().mean())
        res[f"trajectory_coverage_{int(round(a * 100))}"] = float((u_steps <= a).double().mean())
    res["endpoint_calibration_error"] = float(np.mean([abs(res[f"endpoint_coverage_{int(round(a*100))}"] - a)
                                                       for a in levels]))
    res["trajectory_calibration_error"] = float(np.mean([abs(res[f"trajectory_coverage_{int(round(a*100))}"] - a)
                                                         for a in levels]))
    end_nll = -_mixture_logpdf(g[:, None, -1], mu[:, :, -1], lv[:, :, -1], logw).squeeze(1)
    comp = -0.5 * (math.log(2 * math.pi) + lv + (g[:, None] - mu).square() * torch.exp(-lv)).sum((-1, -2))
    traj_nll = -torch.logsumexp(logw + comp, dim=-1) / T
    res["endpoint_NLL_m"] = float(end_nll.mean())
    res["trajectory_NLL_per_step_m"] = float(traj_nll.mean())
    return res, {"u_endpoint": u_end.numpy(), "u_steps": u_steps.numpy()}


def fit_post_hoc_calibration(arr, prob_objective="brier", n_samples=300, seed=0, max_fit=12000):
    """Fit probability temperature and std scale on a calibration split."""
    pred, gt, logp, lv = arr["pred"], arr["gt"], arr["logp"], arr["logvar"]
    if pred.shape[0] > max_fit:  # deterministic subsample keeps the grid search fast
        sel = torch.from_numpy(np.random.RandomState(seed).choice(pred.shape[0], max_fit, replace=False))
        pred, gt, logp, lv = pred[sel], gt[sel], logp[sel], lv[sel]
    temps = np.exp(np.linspace(np.log(0.2), np.log(5.0), 49))
    best_t, best_v = 1.0, float("inf")
    for t in temps:
        if prob_objective == "nll":
            v = mode_probability_metrics(pred, gt, logp, t)["categorical_NLL"]
        else:
            v = leaderboard_metrics(pred, gt, logp, (6,), t)["brier-minFDE@6"]
        if v < best_v:
            best_t, best_v = float(t), v
    scales = np.exp(np.linspace(np.log(0.3), np.log(4.0), 27))
    best_s, best_e = 1.0, float("inf")
    for s in scales:
        m, _ = calibration_metrics(pred, gt, logp, lv, best_t, s, n_samples, seed=seed)
        e = 0.5 * (m["endpoint_calibration_error"] + m["trajectory_calibration_error"])
        if e < best_e:
            best_s, best_e = float(s), e
    return {"prob_temperature": best_t, "prob_objective": prob_objective,
            "prob_objective_value": best_v, "std_scale": best_s, "calibration_error_at_fit": best_e}


def all_metrics(arr, k_list=(1, 6), temperature=1.0, std_scale=1.0, with_calibration=True,
                n_samples=1000, seed=0):
    res = leaderboard_metrics(arr["pred"], arr["gt"], arr["logp"], k_list, temperature)
    res.update(mode_probability_metrics(arr["pred"], arr["gt"], arr["logp"], temperature))
    extra = {}
    if with_calibration:
        cal, extra = calibration_metrics(arr["pred"], arr["gt"], arr["logp"], arr["logvar"],
                                         temperature, std_scale, n_samples, seed=seed)
        res.update(cal)
    res["num_focal_sequences"] = int(arr["pred"].shape[0])
    return res, extra


# =========================================================================
# Drivable-area compliance (official definition)
# =========================================================================
def drivable_area_compliance(world_trajs, cities, avm, max_n_guesses=6):
    """world_trajs: list of [K,T,2] arrays sorted by probability (descending)."""
    scores = []
    for trajs, city in zip(world_trajs, cities):
        n = min(max_n_guesses, len(trajs))
        ok = 0
        for tr in trajs[:n]:
            inside = avm.get_raster_layer_points_boolean(np.asarray(tr), city, "driveable_area")
            ok += int(np.sum(inside) == inside.shape[0])
        scores.append(ok / n)
    return float(np.mean(scores)) if scores else float("nan")
