"""Unit tests for AccumulateGrad-driven shared-parameter reduction timing.

Uses real ``DedicatedState`` hooks and real autograd with lightweight recording
groups. Runs on CPU without a process group.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from dmuon._core.comm import DedicatedCommContext
from dmuon._core.state import DedicatedState, register_root_gradient_hooks


class RecordingGroup:
    """Minimal group recording reduce/reshard events and live ``.grad`` snapshots."""

    _param_dtype = None
    _grad_dtype = None
    _output_dtype = None
    _cast_forward_inputs = False
    reduce_grads_enabled = True

    def __init__(self, params, comm_ctx):
        if isinstance(params, torch.Tensor):
            params = [params]
        self.params = [
            SimpleNamespace(_unsharded_param=p, _orig_param=p) for p in params
        ]
        self.comm_ctx = comm_ctx
        self._post_backward_fired = False
        self._is_unsharded = True
        self._post_forward_indices = []
        self.events: list[str] = []
        self.grad_snapshots: list[float] = []

    def _pre_forward_wait(self):
        pass

    def wait_for_stage1_reduce(self):
        pass

    def wait_for_reduce(self):
        pass

    def unshard(self, **_kw):
        self._is_unsharded = True

    def wait_for_unshard(self):
        pass

    def reshard(self):
        self._is_unsharded = False
        self.events.append("reshard")

    def _record_post_forward(self):
        self._post_forward_indices.append(len(self.comm_ctx.post_forward_order))
        self.comm_ctx.post_forward_order.append(self)

    def _backward_prefetch(self):
        pass

    def reduce_grads(self):
        grads = [
            dp._unsharded_param.grad.sum()
            for dp in self.params
            if dp._unsharded_param.grad is not None
        ]
        self.events.append("reduce")
        self.grad_snapshots.append(float(sum(grads)) if grads else None)
        for dp in self.params:
            dp._unsharded_param.grad = None


def _make_context():
    ctx = object.__new__(DedicatedCommContext)
    ctx.all_states = []
    ctx.post_forward_order = []
    ctx.forward_prefetch_depth = 0
    ctx.post_backward_final_callback_queued = False
    ctx.last_reduced_group = None
    ctx._in_root_post_backward = False
    ctx._parameter_retention_cleanup_error = None
    return ctx


def test_multicall_reduces_once_with_complete_grad():
    class MultiCall(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 4))

        def forward(self, x):
            h = x
            for _ in range(4):
                h = h @ self.w + 1.0
            return h

    torch.manual_seed(0)
    model = MultiCall()
    ref_w = model.w.detach().clone().requires_grad_(True)
    ctx = _make_context()
    group = RecordingGroup(model.w, ctx)
    DedicatedState(model, group, ctx, reshard_after_forward=False)
    register_root_gradient_hooks(model, ctx)

    x = torch.randn(2, 4, requires_grad=True)

    def reference_loss():
        xr = x.detach().clone().requires_grad_(True)
        out = xr
        for _ in range(4):
            out = out @ ref_w + 1.0
        return out.sum()

    ref_grad_once = torch.autograd.grad(reference_loss(), ref_w)[0]
    model(x).sum().backward()
    assert group.events == ["reduce", "reshard"]
    assert group.grad_snapshots[0] == pytest.approx(float(ref_grad_once.sum()))

    # Repeated backward on a retained graph must reduce once per pass with clean state.
    loss = model(x).sum()
    for _ in range(2):
        group.events.clear()
        group.grad_snapshots.clear()
        loss.backward(retain_graph=True)
        assert group.events == ["reduce", "reshard"]
        assert group.grad_snapshots[0] == pytest.approx(float(ref_grad_once.sum()))
        assert ctx.post_backward_final_callback_queued is False


def test_root_boundary_detached_branch_reshards_after_weight_reads():
    """Weight storage must stay live until non-AccumulateGrad weight readers finish.

    Also guards hook registration order when the hook boundary is the root model.
    """
    class RootMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 4))
            self.stop_branch_out = None

        def forward(self, a, b):
            self.stop_branch_out = b @ self.w.detach()
            y_main = a @ self.w
            return (y_main * 2.0).sum() + self.stop_branch_out.sum()

    torch.manual_seed(0)
    model = RootMod()
    ref = RootMod()
    ref.w.data.copy_(model.w.data)
    ctx = _make_context()
    group = RecordingGroup(model.w, ctx)
    DedicatedState(model, group, ctx, reshard_after_forward=False)
    register_root_gradient_hooks(model, ctx)

    # Capture whether weights are still unsharded right before the detach-branch
    # matmul backward (which reads w.detach()) executes.
    state_at_stop_branch_matmul = []
    model.stop_branch_out = None
    orig_forward = model.forward

    def forward_and_probe(a, b):
        self_out = orig_forward(a, b)
        model.stop_branch_out.register_hook(
            lambda _g: state_at_stop_branch_matmul.append(group._is_unsharded)
        )
        return self_out

    model.forward = forward_and_probe
    a = torch.randn(2, 4, requires_grad=True)
    b = torch.randn(2, 4, requires_grad=True)
    ar = a.detach().clone().requires_grad_(True)
    br = b.detach().clone().requires_grad_(True)

    model(a, b).backward()
    ref(ar, br).backward()

    assert state_at_stop_branch_matmul == [True]
    assert b.grad is not None and torch.allclose(b.grad, br.grad, atol=1e-5)
    assert group.grad_snapshots == [pytest.approx(float(ref.w.grad.sum()))]


def test_partially_unused_group_does_not_block_other_groups_overlap():
    """A group with an unused target defers itself, not unrelated ready groups."""
    l0 = nn.Linear(4, 4, bias=False)
    l2_main = nn.Linear(4, 4, bias=False)
    l2_unused = nn.Parameter(torch.randn(4, 4))

    class Seq(nn.Module):
        def __init__(self):
            super().__init__()
            self.l0 = l0
            self.l2_main = l2_main

        def forward(self, x):
            return self.l2_main(torch.relu(self.l0(x)))

    model = Seq()
    ctx = _make_context()
    g0 = RecordingGroup(l0.weight, ctx)
    DedicatedState(model.l0, g0, ctx, reshard_after_forward=False)
    g2 = RecordingGroup([l2_main.weight, l2_unused], ctx)
    DedicatedState(l2_main, g2, ctx, reshard_after_forward=False)
    register_root_gradient_hooks(model, ctx)

    x = torch.randn(2, 4, requires_grad=True)
    snap = {}

    def on_x(_grad):
        snap["g0_reduces"] = g0.events.count("reduce")
        snap["g2_reduces"] = g2.events.count("reduce")

    x.register_hook(on_x)
    model(x).sum().backward()

    assert snap == {"g0_reduces": 1, "g2_reduces": 0}
    assert g2.events.count("reduce") == 1  # root callback flushes deferred group once
