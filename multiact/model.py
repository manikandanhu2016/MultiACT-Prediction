"""
MultiACT: compact dual-stream transformer for multimodal trajectory prediction (Argoverse 1.1).

This single file contains the complete model and its training loss; it depends only on PyTorch.

Architecture
------------
Every token is expressed in its own frame:
  * an agent's frame has its origin at the agent's last observed position and its x-axis along
    its heading (from its own motion, or the direction of the nearest lane if it did not move);
  * a lane's frame has its origin at the lane centroid and its x-axis from start to end.

Stream 1 - temporal agent encoder
    per-step input [position in the agent frame / 10 m, displacement per step, valid flag]
    -> Linear(5, 128) + learned time embedding -> 2-layer Transformer (4 heads, padding-masked)
    -> last step + role embedding (AGENT, AV, OTHERS, PAD) = agent token.
Stream 2 - lane polyline encoder
    9 segments x 11 features (start, end, direction, length, 4 lane flags) in the lane frame
    -> Linear(11, 128), LayerNorm, ReLU -> 2 PointAggregate blocks -> max-pool = lane token.
Relative-pose fusion (x4)
    every token attends to its 16 nearest agents and 32 nearest lanes; the edge feature is an
    embedding (5 -> 64) of [dx, dy, |dp|, cos dtheta, sin dtheta] of the neighbour in the frame
    of the receiving token (offsets in units of 10 m). Keys/values = MLP([edge; neighbour;
    receiver]); multi-head attention (8 heads) + feed-forward; edges updated in layers 1-3.
    Nothing depends on absolute coordinates: the model is invariant to rotating or translating
    the scene.
Decoder, in each agent's frame
    Stage 1 (proposal): K = 6 mode queries attend to the agent's fused neighbourhood
      (cross-attention, then mode self-attention, x2; goal head + goal embedding after the
      first layer) -> proposal = constant-velocity extrapolation + residual (units of 10 m).
    Stage 2 (refinement): each proposal (detached) is embedded; its query attends to the 8 lanes
      nearest to each of three anchor points of the proposal (1 s, 2 s, 3 s) -> mode
      self-attention -> refined trajectory = proposal + residual (units of 2 m), mode scores,
      and per-step standard deviations along and across the agent's heading (cumulative).

Loss (each stage uses its own FDE-best mode)
    Smooth-L1 (all steps + endpoint) of the best proposal + Smooth-L1 of the best stage-1 goal
  + Smooth-L1 (all steps + endpoint) of the best refined trajectory
  + cross-entropy of the refined mode scores towards the FDE-best mode
  + lambda_nll x Gaussian-mixture NLL with means and probabilities detached (trains only the
    standard deviations); lambda_nll = 0.1, ramped in over the first two epochs.

Outputs (shared focal frame, normalised by data.coordinate_scale)
    traj [B,A,K,T,2], traj_logvar [B,A,K,T,2], logits / conf_logp [B,A,K], goal, end_mu, end_logvar.
"""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim, hidden, out_dim, layers=2):
    mods, d = [], in_dim
    for _ in range(layers - 1):
        mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.ReLU(inplace=True)]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


def _get(c, key, default):
    return c.get(key, default) if c is not None else default


# =========================================================================
# Geometry helpers (position [..., 2] in metres, heading [..., 2] = (cos, sin))
# =========================================================================
def to_local(v, heading):
    """Express world-aligned vectors v [..., 2] in the frame with heading (cos, sin) [..., 2]."""
    c, s = heading[..., 0], heading[..., 1]
    return torch.stack((v[..., 0] * c + v[..., 1] * s, -v[..., 0] * s + v[..., 1] * c), dim=-1)


def to_global(v, heading):
    """Inverse of to_local."""
    c, s = heading[..., 0], heading[..., 1]
    return torch.stack((v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c), dim=-1)


def agent_headings(pos_hist, valid, cur):
    """Heading (cos, sin) of each agent from its displacement over 0.5 s, falling back to 1.0 s and
    the whole history. pos_hist [B,A,T,2] metres, valid [B,A,T]. Returns (heading, determined);
    agents that did not move are resolved by the caller (direction of the nearest lane)."""
    B, A = pos_hist.shape[:2]
    heading = torch.zeros(B, A, 2, device=pos_hist.device, dtype=pos_hist.dtype)
    heading[..., 0] = 1.0
    done = torch.zeros(B, A, dtype=torch.bool, device=pos_hist.device)
    last = pos_hist[:, :, cur]
    for back, min_dist in ((5, 0.5), (10, 0.5), (cur, 0.3)):
        j = cur - back
        if j < 0:
            continue
        d = last - pos_hist[:, :, j]
        n = d.norm(dim=-1)
        ok = (~done) & valid[:, :, j] & valid[:, :, cur] & (n > min_dist)
        heading = torch.where(ok.unsqueeze(-1), d / n.clamp_min(1e-6).unsqueeze(-1), heading)
        done = done | ok
    return heading, done


# =========================================================================
# Stream 1: temporal agent encoder (agent frame)
# =========================================================================
class TemporalAgentEncoder(nn.Module):
    def __init__(self, d, obs_len, num_layers=2, nhead=4, ff=256, dropout=0.1, num_types=4):
        super().__init__()
        self.inp = mlp(5, d, d)
        self.time_embed = nn.Parameter(torch.zeros(1, obs_len, d))
        nn.init.normal_(self.time_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(d, nhead, ff, dropout, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, num_layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.type_embed = nn.Embedding(num_types, d)

    def forward(self, feat, step_valid, types):
        # feat [M, T, 5]; step_valid [M, T] (the last step is always valid for real agents)
        x = self.inp(feat) + self.time_embed
        pad = ~step_valid
        pad[:, -1] = False                                   # never fully masked
        x = self.temporal(x, src_key_padding_mask=pad)
        return x[:, -1] + self.type_embed(types)


# =========================================================================
# Stream 2: lane polyline encoder (lane frame), PointNet-style
# =========================================================================
class PointAggregateBlock(nn.Module):
    def __init__(self, d, aggre_out):
        super().__init__()
        self.aggre_out = aggre_out
        self.fc1 = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.ReLU(inplace=True),
                                 nn.Linear(d, d), nn.LayerNorm(d), nn.ReLU(inplace=True))
        self.fc2 = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.ReLU(inplace=True), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                                    # x [M, P, d]
        h = self.fc1(x)
        g = h.max(dim=1, keepdim=True).values.expand_as(h)
        out = self.norm(x + self.fc2(torch.cat([h, g], dim=-1)))
        return out.max(dim=1).values if self.aggre_out else out


class LaneEncoder(nn.Module):
    def __init__(self, d, in_dim=11):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.ReLU(inplace=True))
        self.block1 = PointAggregateBlock(d, aggre_out=False)
        self.block2 = PointAggregateBlock(d, aggre_out=True)

    def forward(self, seg_feat):                             # [M, P-1, in_dim]
        return self.block2(self.block1(self.proj(seg_feat)))


# =========================================================================
# Relative-pose fusion layer
# =========================================================================
class RelPoseFusionLayer(nn.Module):
    def __init__(self, d, d_edge, nhead, ff, dropout, update_edge):
        super().__init__()
        self.update_edge = update_edge
        self.proj_memory = nn.Sequential(nn.Linear(d_edge + 2 * d, d), nn.LayerNorm(d), nn.ReLU(inplace=True))
        if update_edge:
            self.proj_edge = nn.Sequential(nn.Linear(d, d_edge), nn.LayerNorm(d_edge), nn.ReLU(inplace=True))
            self.norm_edge = nn.LayerNorm(d_edge)
        self.attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.norm_attn = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                nn.Linear(ff, d), nn.Dropout(dropout))
        self.norm_ff = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge, nb_idx, key_pad):
        # x [B,N,d]; edge [B,N,k,de]; nb_idx [B,N,k] (neighbours of each receiving token); key_pad [B,N,k]
        B, N, D = x.shape
        k = nb_idx.shape[-1]
        src = x[torch.arange(B, device=x.device).view(B, 1, 1), nb_idx]        # [B,N,k,d]
        tgt = x.unsqueeze(2).expand(B, N, k, D)
        memory = self.proj_memory(torch.cat([edge, src, tgt], dim=-1))       # [B,N,k,d]
        if self.update_edge:
            edge = self.norm_edge(edge + self.proj_edge(memory))
        q = x.reshape(B * N, 1, D)
        mem = memory.reshape(B * N, k, D)
        a, _ = self.attn(q, mem, mem, key_padding_mask=key_pad.reshape(B * N, k), need_weights=False)
        x = self.norm_attn(x + self.drop(a.reshape(B, N, D)))
        x = self.norm_ff(x + self.ff(x))
        return x, edge


# =========================================================================
# Decoder blocks
# =========================================================================
class CrossAttnBlock(nn.Module):
    """Pre-norm cross-attention (queries -> memory) followed by a feed-forward block."""

    def __init__(self, d, nhead, ff, dropout):
        super().__init__()
        self.norm_q = nn.LayerNorm(d)
        self.norm_k = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, mem, pad):                      # q [Bq,Nq,D], mem [Bq,Nk,D], pad [Bq,Nk] True = ignore
        k = self.norm_k(mem)
        a, _ = self.attn(self.norm_q(q), k, k, key_padding_mask=pad, need_weights=False)
        q = q + self.drop(a)
        return q + self.drop(self.ff(self.norm_ff(q)))


def self_attn_layer(d, nhead, ff, dropout):
    return nn.TransformerEncoderLayer(d, nhead, ff, dropout, batch_first=True, norm_first=True)


# =========================================================================
# MultiACT
# =========================================================================
class MultiACT(nn.Module):
    def __init__(self, cfg):
        """cfg: dict-like with sections data, model and loss (see configs/multiact.yaml)."""
        super().__init__()
        c, dcfg, L = cfg["model"], cfg["data"], cfg.get("loss", {})
        d = int(_get(c, "d_model", 128))
        self.d = d
        self.obs_len, self.pred_len = int(dcfg["obs_len"]), int(dcfg["pred_len"])
        self.K = int(_get(c, "K", 6))
        self.scale = float(_get(dcfg, "coordinate_scale", 50.0))
        dropout = float(_get(c, "dropout", 0.1))
        nhead = int(_get(c, "nhead", 8))
        ff = int(_get(c, "dim_feedforward", 2 * d))
        d_edge = int(_get(c, "d_edge", 64))
        T = self.pred_len
        self.k_agents = int(_get(c, "k_agents", 16))
        self.k_lanes = int(_get(c, "k_lanes", 32))
        self.head_scale_m = float(_get(c, "head_scale_m", 10.0))   # proposal heads output units of 10 m
        self.std_floor_m = float(_get(c, "std_floor_m", 0.02))
        self.std_step_m = float(_get(c, "std_step_m", 0.05))

        # stream 1 and stream 2
        self.agent_encoder = TemporalAgentEncoder(d, self.obs_len, int(_get(c, "temporal_layers", 2)),
                                                  int(_get(c, "temporal_nhead", 4)), ff, dropout,
                                                  int(_get(c, "num_agent_types", 4)))
        self.lane_encoder = LaneEncoder(d, in_dim=11)
        self.token_type = nn.Embedding(2, d)                 # 0 agent, 1 lane
        # relative-pose fusion
        self.edge_embed = mlp(5, d_edge, d_edge)
        n_layers = int(_get(c, "num_fusion_layers", 4))
        self.fusion = nn.ModuleList([
            RelPoseFusionLayer(d, d_edge, nhead, ff, dropout, update_edge=i < n_layers - 1)
            for i in range(n_layers)])
        # decoder: mode queries, goal stage and output heads
        self.mode_embed = nn.Parameter(torch.randn(self.K, d))
        self.mode_proj = mlp(d, d, d)
        self.goal_head = mlp(d, d, 2, layers=3)
        self.goal_embed = mlp(2, d, d)
        self.loc_head = mlp(d, d, T * 2, layers=3)                   # stage-1 proposal residual
        self.std_head = mlp(d, d, T * 2, layers=2)                   # std along / across the heading
        self.cls_head = mlp(d, d, 1, layers=3)                       # mode score
        # stage 1: scene-aware proposal
        nd = max(1, int(_get(c, "num_decoder_layers", 2)))
        self.prop_mem = mlp(d + d_edge, d, d)
        self.prop_cross = nn.ModuleList([CrossAttnBlock(d, nhead, ff, dropout) for _ in range(nd)])
        self.prop_self = nn.ModuleList([self_attn_layer(d, nhead, ff, dropout) for _ in range(nd)])
        self.prop_norm = nn.LayerNorm(d)
        # stage 2: lane-conditioned refinement
        self.ref_steps = [int(s) for s in _get(c, "refine_anchor_steps", [9, 19, 29])]
        self.ref_k = int(_get(c, "refine_k_lanes", 8))
        self.refine_scale_m = float(_get(c, "refine_scale_m", 2.0))
        J = len(self.ref_steps)
        self.traj_embed = mlp(T * 2, d, d)
        self.ref_edge = mlp(5 + J, d_edge, d_edge)
        self.ref_mem = mlp(d + d_edge, d, d)
        self.ref_cross = CrossAttnBlock(d, nhead, ff, dropout)
        self.ref_self = self_attn_layer(d, nhead, ff, dropout)
        self.ref_norm = nn.LayerNorm(d)
        self.ref_loc_head = mlp(d, d, T * 2, layers=3)

        # loss weights
        self.lambda_prop = float(_get(L, "lambda_prop", 1.0))
        self.lambda_reg = float(_get(L, "lambda_reg", 1.0))
        self.lambda_end = float(_get(L, "lambda_end", 1.0))
        self.lambda_goal = float(_get(L, "lambda_goal", 1.0))
        self.lambda_cls = float(_get(L, "lambda_cls", 1.0))
        self.lambda_nll = float(_get(L, "lambda_nll", 0.1))
        self.huber_beta = float(_get(L, "huber_beta", 1.0))
        self.aux_weight = float(_get(L, "aux_weight", 1.0))
        self.nll_warmup_start = int(_get(L, "nll_warmup_start", 0))
        self.nll_warmup_end = int(_get(L, "nll_warmup_end", 2))
        self.current_epoch = 0
        self._last_loss_terms = {}

    # --------------------------------------------------------------- utils
    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def effective_nll_weight(self):
        if self.current_epoch <= self.nll_warmup_start:
            return 0.0
        span = max(1, self.nll_warmup_end - self.nll_warmup_start)
        return self.lambda_nll * min(1.0, (self.current_epoch - self.nll_warmup_start) / span)

    @staticmethod
    def _knn(pos_q, pos_k, valid_k, k):
        """Indices [B,Nq,k'] of the k nearest valid keys (k' = min(k, Nk)) and their validity."""
        Nk = pos_k.shape[1]
        kk = min(k, Nk)
        dist = torch.cdist(pos_q, pos_k)                                  # [B,Nq,Nk]
        dist = dist.masked_fill(~valid_k.unsqueeze(1), float("inf"))
        dv, idx = dist.topk(kk, dim=-1, largest=False)
        return idx, torch.isfinite(dv)

    # ---------------------------------------------------------------- poses
    def _poses(self, batch):
        s = batch["scale"].float().view(-1, 1, 1)
        past = batch["past_trajs"].float()
        B, A, T, _ = past.shape
        hist = past[..., :2] * s.unsqueeze(-1)                            # metres, focal frame
        step_valid = past[..., 4] > 0.5
        agent_valid = batch["agent_masks"].bool() & step_valid[:, :, -1]
        a_pos = hist[:, :, -1]
        a_head, a_moving = agent_headings(hist, step_valid, T - 1)

        lanes = batch["lane_segs"].float()                                # [B,L,P-1,11]
        lane_valid = batch["lane_masks"].bool()
        pts = torch.cat([lanes[..., 0:2], lanes[..., -1:, 2:4]], dim=2) * s.unsqueeze(-1)   # [B,L,P,2]
        l_pos = pts.mean(dim=2)
        d = pts[:, :, -1] - pts[:, :, 0]
        n = d.norm(dim=-1, keepdim=True)
        l_head = torch.where(n > 1e-3, d / n.clamp_min(1e-6), torch.tensor([1.0, 0.0], device=d.device))
        # agents that did not move take the direction of the nearest lane (parked or waiting
        # vehicles are aligned with the road), which keeps the model frame-invariant
        if lanes.shape[1] > 0:
            dist = torch.cdist(a_pos, l_pos).masked_fill(~lane_valid.unsqueeze(1), float("inf"))
            dmin, near = dist.min(dim=-1)
            lane_dir = torch.gather(l_head, 1, near.unsqueeze(-1).expand(B, A, 2))
            use = (~a_moving) & torch.isfinite(dmin)
            a_head = torch.where(use.unsqueeze(-1), lane_dir, a_head)
        return hist, step_valid, agent_valid, a_pos, a_head, lanes, pts, lane_valid, l_pos, l_head

    # ------------------------------------------------------------- forward
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        ctx = self.encode(batch)
        dec = self.decode(ctx)
        return self._assemble(batch, ctx, dec)

    def encode(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Both streams and the relative-pose fusion."""
        hist, step_valid, agent_valid, a_pos, a_head, lanes, pts, lane_valid, l_pos, l_head = self._poses(batch)
        past = batch["past_trajs"].float()
        B, A, To, _ = past.shape
        L = lanes.shape[1]
        D = self.d
        dev = past.device

        # stream 1: agent histories in their own frames
        rel = to_local(hist - a_pos.unsqueeze(2), a_head.unsqueeze(2))            # [B,A,T,2] metres
        disp = to_local(past[..., 2:4], a_head.unsqueeze(2))                    # metres / step
        feat = torch.cat([rel / 10.0, disp, step_valid.float().unsqueeze(-1)], dim=-1)
        feat = feat * step_valid.unsqueeze(-1)
        ai = agent_valid.nonzero(as_tuple=True)
        agent_tok = torch.zeros(B, A, D, device=dev, dtype=feat.dtype)
        if ai[0].numel():
            agent_tok[ai] = self.agent_encoder(feat[ai], step_valid[ai].clone(),
                                               batch["agent_types"][ai].clamp(0, 3))

        # stream 2: lane polylines in their own frames
        lane_tok = torch.zeros(B, L, D, device=dev, dtype=feat.dtype)
        li = lane_valid.nonzero(as_tuple=True)
        if li[0].numel():
            lp, lh = l_pos[li].unsqueeze(1), l_head[li].unsqueeze(1)
            p = pts[li]
            start = to_local(p[:, :-1] - lp, lh) / 10.0
            end = to_local(p[:, 1:] - lp, lh) / 10.0
            dirn = to_local(lanes[li][..., 4:6], lh)
            seg = torch.cat([start, end, dirn, lanes[li][..., 6:7], lanes[li][..., 7:11]], dim=-1)
            lane_tok[li] = self.lane_encoder(seg)

        # relative-pose fusion over agents and lanes
        x = torch.cat([agent_tok + self.token_type.weight[0], lane_tok + self.token_type.weight[1]], dim=1)
        pos = torch.cat([a_pos, l_pos], dim=1)
        head = torch.cat([a_head, l_head], dim=1)
        valid = torch.cat([agent_valid, lane_valid], dim=1)
        x = x * valid.unsqueeze(-1)
        idx_parts, ok_parts = [], []
        if self.k_agents > 0:
            ia, oka = self._knn(pos, a_pos, agent_valid, self.k_agents)
            idx_parts.append(ia); ok_parts.append(oka)
        if self.k_lanes > 0 and L > 0:
            il, okl = self._knn(pos, l_pos, lane_valid, self.k_lanes)
            idx_parts.append(il + A); ok_parts.append(okl)
        nb_idx = torch.cat(idx_parts, dim=-1)                                     # [B,N,k]
        nb_ok = torch.cat(ok_parts, dim=-1)
        bidx = torch.arange(B, device=dev).view(B, 1, 1)
        src_pos, src_head = pos[bidx, nb_idx], head[bidx, nb_idx]                 # [B,N,k,2]
        off = to_local(src_pos - pos.unsqueeze(2), head.unsqueeze(2))             # neighbour in receiver frame
        rel_c = (src_head * head.unsqueeze(2)).sum(-1)
        rel_s = head.unsqueeze(2)[..., 0] * src_head[..., 1] - head.unsqueeze(2)[..., 1] * src_head[..., 0]
        rpe = torch.cat([off / 10.0, off.norm(dim=-1, keepdim=True) / 10.0,
                         rel_c.unsqueeze(-1), rel_s.unsqueeze(-1)], dim=-1)
        edge = self.edge_embed(rpe)
        key_pad = ~nb_ok
        key_pad = key_pad & valid.unsqueeze(-1)            # invalid query rows: unmask (outputs discarded)
        key_pad[..., 0] = key_pad[..., 0] & nb_ok.any(-1)  # keep at least one key
        for layer in self.fusion:
            x, edge = layer(x, edge, nb_idx, key_pad)
            x = x * valid.unsqueeze(-1)

        return {"x": x, "edge": edge, "nb_idx": nb_idx, "key_pad": key_pad, "ai": ai, "A": A, "L": L,
                "a_pos": a_pos, "a_head": a_head, "l_pos": l_pos, "l_head": l_head, "lane_valid": lane_valid,
                "disp": disp, "step_valid": step_valid, "B": B}

    def cv_prior_traj(self, ctx, M):
        """Constant-velocity extrapolation in each agent's frame, [M,1,T,2] metres."""
        ai, disp, step_valid = ctx["ai"], ctx["disp"], ctx["step_valid"]
        T, dev = self.pred_len, disp.device
        dv = disp[ai][:, -5:]                                                     # [M,5,2] metres / step
        sv = step_valid[ai][:, -5:].float()
        ok = sv[:, 1:] * sv[:, :-1]
        vel = (dv[:, 1:] * ok.unsqueeze(-1)).sum(1) / ok.sum(1, keepdim=True).clamp_min(1.0)
        steps = torch.arange(1, T + 1, device=dev, dtype=vel.dtype).view(1, 1, T, 1)
        return vel.view(M, 1, 1, 2) * steps

    def std_from(self, raw_head_out, M, K):
        """Standard deviation along and across the heading, cumulative over time, [M,K,T,2] metres."""
        raw = F.softplus(raw_head_out).view(M, K, self.pred_len, 2)
        return self.std_floor_m + torch.cumsum(raw * self.std_step_m, dim=2)

    def decode(self, ctx):
        x, ai, A = ctx["x"], ctx["ai"], ctx["A"]
        h = x[:, :A][ai]                                                          # [M,D]
        M, K, T = h.shape[0], self.K, self.pred_len
        cv = self.cv_prior_traj(ctx, M)

        # stage 1: mode queries attend to the agent's fused neighbourhood
        edge = ctx["edge"][:, :A][ai]                                             # [M,k,de]
        nb = ctx["nb_idx"][:, :A][ai]                                             # [M,k]
        pad = ctx["key_pad"][:, :A][ai]                                           # [M,k]
        src = x[ai[0].unsqueeze(-1), nb]                                          # [M,k,D]
        mem = self.prop_mem(torch.cat([edge, src], dim=-1))
        m = self.mode_proj(h.unsqueeze(1) + self.mode_embed.unsqueeze(0))         # [M,K,D]
        goal = None
        for i, (cross, selfl) in enumerate(zip(self.prop_cross, self.prop_self)):
            m = cross(m, mem, pad)
            if i == 0:
                goal = cv[:, :, -1] + self.head_scale_m * self.goal_head(m)      # [M,K,2] metres
                m = m + self.goal_embed(goal.detach() / 10.0)
            m = selfl(m)
        m = self.prop_norm(m)
        loc_p = cv + self.head_scale_m * self.loc_head(m).view(M, K, T, 2)

        # stage 2: refine each proposal against the lanes along its path
        prop = loc_p.detach()
        r = m + self.traj_embed((prop / 10.0).reshape(M, K, T * 2))
        Lmax = ctx["L"]
        lane_valid = ctx["lane_valid"][ai[0]]                                     # [M,L]
        if Lmax > 0 and self.ref_k > 0:
            hp, hh = ctx["a_pos"][ai].unsqueeze(1), ctx["a_head"][ai].unsqueeze(1)
            l_loc = to_local(ctx["l_pos"][ai[0]] - hp, hh)                       # lane centres, agent frame
            l_dir = to_local(ctx["l_head"][ai[0]], hh)                            # lane directions, agent frame
            J = len(self.ref_steps)
            anchors = prop[:, :, self.ref_steps]                                  # [M,K,J,2]
            dist = torch.cdist(anchors.reshape(M, K * J, 2), l_loc)               # [M,KJ,L]
            dist = dist.masked_fill(~lane_valid.unsqueeze(1), float("inf"))
            kk = min(self.ref_k, Lmax)
            dv, idx = dist.topk(kk, dim=-1, largest=False)                        # [M,KJ,kk]
            ok = torch.isfinite(dv)
            g = lambda v: torch.gather(v.unsqueeze(1).expand(M, K * J, *v.shape[1:]), 2,
                                       idx.unsqueeze(-1).expand(M, K * J, kk, v.shape[-1]))
            lane_tok = x[:, A:][ai[0]]                                            # [M,L,D]
            tok, pos_g, dir_g = g(lane_tok), g(l_loc), g(l_dir)                   # [M,KJ,kk,*]
            off = pos_g - anchors.reshape(M, K * J, 1, 2)
            anchor_id = torch.eye(J, device=x.device, dtype=off.dtype).repeat(K, 1)   # [KJ,J]
            e = torch.cat([off / 10.0, off.norm(dim=-1, keepdim=True) / 10.0, dir_g,
                           anchor_id.view(1, K * J, 1, J).expand(M, K * J, kk, J)], dim=-1)
            memr = self.ref_mem(torch.cat([self.ref_edge(e), tok], dim=-1))       # [M,KJ,kk,D]
            memr = memr.view(M, K, J * kk, -1).reshape(M * K, J * kk, -1)
            padr = (~ok).view(M, K, J * kk).reshape(M * K, J * kk).clone()
            padr[:, 0] = False                                                    # never an all-masked row
            r = self.ref_cross(r.reshape(M * K, 1, -1), memr, padr).view(M, K, -1)
        r = self.ref_norm(self.ref_self(r))
        loc = prop + self.refine_scale_m * self.ref_loc_head(r).view(M, K, T, 2)
        return {"loc": loc, "std": self.std_from(self.std_head(r), M, K), "goal": goal,
                "logits": self.cls_head(r).squeeze(-1), "loc_prop": loc_p}

    def _assemble(self, batch, ctx, dec):
        ai, a_pos, a_head, B, A = ctx["ai"], ctx["a_pos"], ctx["a_head"], ctx["B"], ctx["A"]
        loc, std, goal, logits = dec["loc"], dec["std"], dec["goal"], dec["logits"]
        M, K, T = loc.shape[0], loc.shape[1], loc.shape[2]
        # back to the shared focal frame, normalised by the coordinate scale
        s = batch["scale"].float()[ai[0]].view(M, 1, 1, 1)
        hp, hh = a_pos[ai].view(M, 1, 1, 2), a_head[ai].view(M, 1, 1, 2)
        traj_f = (to_global(loc, hh) + hp) / s
        goal_f = (to_global(goal, hh[:, :, 0]) + hp[:, :, 0]) / s[:, :, 0]
        # rotate diag(var_along, var_across) from the agent frame to the focal frame and keep the
        # diagonal (exact for the focal agent, whose frame is the focal frame)
        va, vc = std[..., 0].square(), std[..., 1].square()
        cc, ss = hh[..., 0].square(), hh[..., 1].square()                          # [M,1,1]
        var_f = torch.stack((cc * va + ss * vc, ss * va + cc * vc), dim=-1)
        logvar = torch.log(var_f / s.square())

        def scatter(v, fill=0.0):
            full = v.new_full((B, A) + tuple(v.shape[1:]), fill)
            full[ai] = v
            return full

        logits_full = scatter(logits)
        return {
            "traj": scatter(traj_f),
            "traj_logvar": scatter(logvar),
            "logits": logits_full,
            "conf_logp": F.log_softmax(logits_full, dim=-1),
            "goal": scatter(goal_f),
            "end_mu": scatter(traj_f[:, :, -1]),
            "end_logvar": scatter(logvar[:, :, -1]),
            # agent-frame tensors for the loss (valid agents only)
            "_ai": ai, "_loc": loc, "_std": std, "_goal": goal, "_logits": logits,
            "_pos": a_pos[ai], "_head": a_head[ai], "_loc_prop": dec["loc_prop"],
        }

    # ---------------------------------------------------------------- loss
    def loss(self, out, batch):
        ai = out["_ai"]
        agent_masks = batch["agent_masks"].bool()
        target_full = agent_masks & batch.get("target_masks", agent_masks).bool()
        if "has_future" in batch:
            target_full = target_full & batch["has_future"].bool().unsqueeze(1)
        sel = target_full[ai]
        if not bool(sel.any()):
            self._last_loss_terms = {}
            return out["_loc"].sum() * 0.0
        types = batch["agent_types"][ai][sel]
        w = torch.where(types == 0, torch.ones_like(types, dtype=torch.float32),
                        torch.full_like(types, self.aux_weight, dtype=torch.float32))
        wsum = w.sum().clamp_min(1e-6)
        s = batch["scale"].float()[ai[0][sel]].view(-1, 1, 1)
        gt_f = batch["fut_trajs"].float()[ai][sel] * s
        gt = to_local(gt_f - out["_pos"][sel].unsqueeze(1), out["_head"][sel].unsqueeze(1))   # agent frame, metres
        loc, std = out["_loc"][sel].float(), out["_std"][sel].float()
        goal, logits = out["_goal"][sel].float(), out["_logits"][sel].float()
        N, K, T, _ = loc.shape
        rows = torch.arange(N, device=loc.device)
        hb = self.huber_beta

        def wta(trajs):
            err = (trajs - gt.unsqueeze(1)).norm(dim=-1)                          # [N,K,T]
            win = err[..., -1].argmin(-1)
            best = trajs[rows, win]
            reg = F.smooth_l1_loss(best, gt, beta=hb, reduction="none").sum(-1).mean(-1)
            endl = F.smooth_l1_loss(best[:, -1], gt[:, -1], beta=hb, reduction="none").sum(-1)
            return err, win, reg, endl

        err, win, reg, endl = wta(loc)
        err_p, _, reg_p, end_p = wta(out["_loc_prop"][sel].float())
        gw = (goal - gt[:, None, -1]).norm(dim=-1).argmin(-1)
        goal_l = F.smooth_l1_loss(goal[rows, gw], gt[:, -1], beta=hb, reduction="none").sum(-1)
        logp = F.log_softmax(logits, -1)
        ce = F.nll_loss(logp, win, reduction="none")
        lam_nll = self.effective_nll_weight()
        var = std.square()
        sq = (gt.unsqueeze(1) - loc.detach()).square()
        nll_mode = (0.5 * (torch.log(2 * math.pi * var) + sq / var)).sum(-1).sum(-1) * 2.0
        nll = -torch.logsumexp(logp.detach() - nll_mode, dim=-1) / T

        def wmean(v):
            return (v * w).sum() / wsum

        terms = {"reg": wmean(reg), "end": wmean(endl), "prop_reg": wmean(reg_p), "prop_end": wmean(end_p),
                 "goal": wmean(goal_l), "cls": wmean(ce), "nll": wmean(nll)}
        total = (self.lambda_reg * terms["reg"] + self.lambda_end * terms["end"]
                 + self.lambda_prop * (self.lambda_reg * terms["prop_reg"] + self.lambda_end * terms["prop_end"])
                 + self.lambda_goal * terms["goal"] + self.lambda_cls * terms["cls"] + lam_nll * terms["nll"])
        with torch.no_grad():
            log = {kk: float(v.detach()) for kk, v in terms.items()}
            fw = types == 0
            if fw.any():
                nf = int(fw.sum())
                log["train_focal_minFDE"] = float(err[fw][..., -1].min(-1).values.mean())
                log["train_focal_minADE"] = float(err[fw][torch.arange(nf, device=loc.device), win[fw]].mean())
                log["train_focal_minFDE_prop"] = float(err_p[fw][..., -1].min(-1).values.mean())
                log["train_focal_p_best"] = float(logp[fw].exp()[torch.arange(nf, device=loc.device), win[fw]].mean())
            log["train_all_minFDE"] = float(err[..., -1].min(-1).values.mean())
            log["targets_per_batch"] = float(N)
            log["lambda_nll_eff"] = lam_nll
        self._last_loss_terms = log
        return total

    # ---------------------------------------------------------- inference
    @torch.no_grad()
    def predict(self, batch, K=None):
        """Forward pass; with K < 6, keeps the K most probable modes and renormalises."""
        out = self.forward(batch)
        K = self.K if K is None else int(K)
        if K < self.K:
            idx = torch.argsort(out["conf_logp"], dim=-1, descending=True, stable=True)[..., :K]
            g = lambda v: torch.gather(v, 2, idx.view(*idx.shape, *([1] * (v.dim() - 3))).expand(
                *idx.shape, *v.shape[3:]))
            for key in ("traj", "traj_logvar", "goal", "end_mu", "end_logvar", "logits"):
                out[key] = g(out[key])
            out["conf_logp"] = F.log_softmax(out["logits"], -1)
        return out
