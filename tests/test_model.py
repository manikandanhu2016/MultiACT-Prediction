"""Unit tests of the MultiACT model on synthetic scenes (no dataset needed).

    python -m pytest tests -q
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from multiact.config import load_config  # noqa: E402
from multiact.model import MultiACT  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints", "multiact_argoverse1.pt")


def cfg():
    return load_config(os.path.join(ROOT, "configs", "multiact.yaml"))


def synthetic_batch(B=2, A=6, L=12, seed=0, scale=50.0):
    """Agents moving roughly along +x on a few straight lanes, in the focal frame."""
    g = torch.Generator().manual_seed(seed)
    T, F, P = 20, 30, 10
    t = torch.arange(T + F, dtype=torch.float32)
    start = torch.randn(B, A, 1, 2, generator=g) * 15
    vel = torch.randn(B, A, 1, 2, generator=g) * 0.4 + torch.tensor([1.0, 0.0])
    xy = start + vel * (t.view(1, 1, -1, 1) - (T - 1))          # metres, zero at t = 19 for agent 0
    xy[:, 0] -= xy[:, 0, T - 1:T].clone()
    past = torch.zeros(B, A, T, 5)
    past[..., :2] = xy[:, :, :T] / scale
    past[..., 1:, 2:4] = xy[:, :, 1:T] - xy[:, :, :T - 1]
    past[..., 4] = 1.0
    lanes = torch.zeros(B, L, P - 1, 11)
    off = torch.randn(B, L, 1, 2, generator=g) * 20
    pts = off + torch.stack([torch.linspace(-20, 20, P), torch.zeros(P)], -1)  # [B,L,P,2]
    d = pts[:, :, 1:] - pts[:, :, :-1]
    lanes[..., 0:2] = pts[:, :, :-1] / scale
    lanes[..., 2:4] = pts[:, :, 1:] / scale
    lanes[..., 4:6] = d / d.norm(dim=-1, keepdim=True)
    lanes[..., 6] = d.norm(dim=-1) / 10.0
    types = torch.full((B, A), 2, dtype=torch.long)
    types[:, 0], types[:, 1] = 0, 1
    return {"past_trajs": past, "fut_trajs": xy[:, :, T:] / scale, "agent_masks": torch.ones(B, A, dtype=torch.bool),
            "target_masks": torch.ones(B, A, dtype=torch.bool), "agent_types": types,
            "lane_segs": lanes, "lane_masks": torch.ones(B, L, dtype=torch.bool),
            "has_future": torch.ones(B, dtype=torch.bool), "scale": torch.full((B,), scale)}


def transform(batch, angle, shift, scale=50.0):
    """Rotate and translate every position of the scene (directions only rotate)."""
    c, s = math.cos(angle), math.sin(angle)
    R = torch.tensor([[c, -s], [s, c]])
    sh = torch.tensor(shift) / scale
    out = dict(batch)
    p = batch["past_trajs"].clone()
    p[..., :2] = p[..., :2] @ R.T + sh
    p[..., 2:4] = p[..., 2:4] @ R.T
    out["past_trajs"] = p
    out["fut_trajs"] = batch["fut_trajs"] @ R.T + sh
    ln = batch["lane_segs"].clone()
    ln[..., 0:2] = ln[..., 0:2] @ R.T + sh
    ln[..., 2:4] = ln[..., 2:4] @ R.T + sh
    ln[..., 4:6] = ln[..., 4:6] @ R.T
    out["lane_segs"] = ln
    return out, R, sh


def test_parameter_count():
    assert sum(p.numel() for p in MultiACT(cfg()).parameters()) == 2_314_551


def test_shapes_and_probabilities():
    torch.manual_seed(0)
    m = MultiACT(cfg()).eval()
    b = synthetic_batch()
    with torch.no_grad():
        out = m(b)
    assert out["traj"].shape == (2, 6, 6, 30, 2)
    assert out["traj_logvar"].shape == (2, 6, 6, 30, 2)
    assert torch.allclose(out["conf_logp"].exp().sum(-1), torch.ones(2, 6), atol=1e-5)
    assert torch.isfinite(out["traj"]).all()


def test_rotation_translation_invariance():
    """Rotating and translating the whole scene rotates and translates the prediction with it."""
    torch.manual_seed(0)
    m = MultiACT(cfg()).eval()
    b = synthetic_batch(B=1)
    b2, R, sh = transform(b, angle=0.7, shift=[13.0, -8.0])
    with torch.no_grad():
        y1, y2 = m(b)["traj"], m(b2)["traj"]
        l1, l2 = m(b)["logits"], m(b2)["logits"]
    assert torch.allclose(y1 @ R.T + sh, y2, atol=2e-4)
    assert torch.allclose(l1, l2, atol=1e-3)


def test_loss_backward():
    torch.manual_seed(0)
    m = MultiACT(cfg()).train()
    m.set_epoch(3)
    b = synthetic_batch()
    loss = m.loss(m(b), b)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, missing


def test_predict_top_k():
    torch.manual_seed(0)
    m = MultiACT(cfg()).eval()
    out = m.predict(synthetic_batch(), K=1)
    assert out["traj"].shape[2] == 1
    assert torch.allclose(out["conf_logp"].exp(), torch.ones_like(out["conf_logp"]))


def test_released_checkpoint_loads():
    if not os.path.exists(CKPT):
        return
    from multiact.utils import load_model
    m, _ = load_model(cfg(), CKPT, "cpu")
    with torch.no_grad():
        out = m(synthetic_batch())
    assert torch.isfinite(out["traj"]).all()
