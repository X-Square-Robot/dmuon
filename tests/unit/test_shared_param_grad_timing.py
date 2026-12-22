from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from dmuon._core.comm import DedicatedCommContext
from dmuon._core.state import DedicatedState, register_root_gradient_hooks


class _FakeGroup:
    _pre_forward_wait = wait_for_unshard = _backward_prefetch = lambda self: None  # noqa: E731
    wait_for_stage1_reduce = wait_for_reduce = lambda self: None  # noqa: E731

    def __init__(self, param, comm_ctx):
        self.params = [SimpleNamespace(_unsharded_param=param, requires_grad=True)]
        self.comm_ctx = comm_ctx
        self.reduce_grads_enabled = True
        self._post_backward_fired = self._grad_ready = False
        self._defer_to_root = self._has_aliased_params = self.unsharded = False
        self._inflight_bwd = self.reduce_calls = self.unshard_calls = 0
        self._post_forward_indices, self.reshard_snapshots = [], []

    def unshard(self, **_kw):
        if not self.unsharded:
            self.unsharded = True
            self.unshard_calls += 1

    def reshard(self):
        if self._grad_ready:
            assert self._inflight_bwd == 0
            self.reshard_snapshots.append((self._grad_ready, self._inflight_bwd))
        self.unsharded = False

    def _record_post_forward(self):
        self._post_forward_indices.append(len(self.comm_ctx.post_forward_order))
        self.comm_ctx.post_forward_order.append(self)

    def reduce_grads(self):
        self.reduce_calls += 1


def _build(calls=1, use_ckpt=False, mid_hook=None, nested_dict=False):
    class _MultiOut(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            h = self.proj(x * 1.0)
            if mid_hook is not None and h.requires_grad:
                h.register_hook(mid_hook)
            return {"losses": {"main": h, "aux": h * 2.0}}

    class _Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = _MultiOut() if nested_dict else nn.Linear(4, 4, bias=False)

        def forward(self, x):
            if nested_dict:
                return self.layer(x)
            for i in range(calls):
                x = (
                    checkpoint(self.layer, x * 1.0, use_reentrant=True)
                    if use_ckpt
                    else self.layer(x * 1.0)
                )
                if mid_hook is not None and i == 2 and x.requires_grad:
                    x.register_hook(mid_hook)
            return x

    ctx = object.__new__(DedicatedCommContext)
    ctx.all_states, ctx.post_forward_order, ctx.canonical_order = [], [], []
    ctx.forward_prefetch_depth = 0
    ctx.post_backward_final_callback_queued = ctx._in_root_post_backward = False
    ctx.last_reduced_group = None
    model = _Root()
    param = model.layer.proj.weight if nested_dict else model.layer.weight
    group = _FakeGroup(param, ctx)
    DedicatedState(model.layer, group, ctx, reshard_after_forward=True)
    register_root_gradient_hooks(model, ctx)
    return model, group, ctx


def test_multicall_no_grad_and_multi_forward():
    mid = []
    model, group, ctx = _build(
        calls=6,
        mid_hook=lambda _g: mid.append((group.reduce_calls, group.unsharded)),
    )
    ref_w = model.layer.weight.detach().clone().requires_grad_(True)
    x = torch.randn(2, 4, requires_grad=True)
    model(x).sum().backward()
    xr = x.detach().clone()
    for _ in range(6):
        xr = F.linear(xr * 1.0, ref_w)
    xr.sum().backward()
    assert mid == [(0, True)] and group.reduce_calls == 1 and not group.unsharded
    assert group.reshard_snapshots == [(True, 0)]
    torch.testing.assert_close(model.layer.weight.grad, ref_w.grad)

    order1 = list(ctx.post_forward_order)
    with torch.no_grad():
        assert not model(torch.randn(2, 4, requires_grad=True)).requires_grad
    assert ctx.post_forward_order == order1

    m2, g2, _ = _build(calls=1)
    rw2 = m2.layer.weight.detach().clone().requires_grad_(True)
    x1, x2 = torch.randn(2, 4, requires_grad=True), torch.randn(2, 4, requires_grad=True)
    (m2(x1) + m2(x2)).sum().backward()
    (F.linear(x1.detach(), rw2) + F.linear(x2.detach(), rw2)).sum().backward()
    assert g2.reduce_calls == 1 and g2.reshard_snapshots == [(True, 0)]
    torch.testing.assert_close(m2.layer.weight.grad, rw2.grad)


def test_retain_graph_autograd_grad_reentrant_ckpt_and_nested_output():
    model, group, _ = _build(calls=2)
    x = torch.randn(2, 4, requires_grad=True)
    loss = model(x).sum()
    assert torch.autograd.grad(loss, x, retain_graph=True)[0] is not None
    assert group.reduce_calls == 0
    loss.backward(retain_graph=True)
    assert group.reduce_calls == 1 and not group.unsharded
    loss.backward()
    assert group.reduce_calls == 2 and group.reshard_snapshots == [(True, 0), (True, 0)]

    ckpt_model, ckpt_group, ckpt_ctx = _build(calls=1, use_ckpt=True)
    for step in range(1, 4):
        xc, seen = torch.randn(2, 4, requires_grad=True), []
        xc.register_hook(lambda _g, _s=seen: _s.append(ckpt_group.reduce_calls))
        ckpt_model(xc).sum().backward()
        assert seen == [step - 1] and ckpt_group.reduce_calls == step and not ckpt_group.unsharded
        assert ckpt_ctx.post_forward_order == [ckpt_group]
        assert ckpt_group._post_forward_indices == [0]

    seen_nested = []
    nm, ng, _ = _build(
        nested_dict=True,
        mid_hook=lambda _g: seen_nested.append((ng.unsharded, ng.reduce_calls)),
    )
    out = nm(torch.randn(2, 4, requires_grad=True))
    out["losses"]["aux"].sum().backward()
    assert seen_nested == [(True, 0)] and ng.reduce_calls == 1 and not ng.unsharded
