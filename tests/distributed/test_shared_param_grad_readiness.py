"""Multi-process regression tests for shared / multi-call gradient readiness.

Runs on CUDA (NCCL) when available, Ascend NPU (HCCL) when available, and falls
back to CPU Gloo (world_size=2) so the same cases run on CPU-only machines.
"""

import copy
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import device_mesh, fsdp
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import dmuon  # noqa: E402
from dmuon._core.device import cuda_is_available  # noqa: E402


class _SharedGasNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False)])
        self.ln = nn.LayerNorm(8)
        self.head = nn.Linear(8, 4, bias=False)

    def forward(self, x):
        return self.head(self.ln(self.layers[0](self.layers[0](x)))).square().mean()


class _MultiFwdNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(8, 8, bias=False), nn.GELU(), nn.Linear(8, 8, bias=False))

    def forward(self, x):
        return self.trunk(x).square().mean()


class _FunctionalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, 8) * 0.1)

    def forward(self, x):
        return F.linear(x, self.weight) + F.linear(x * 0.5, self.weight)


class _FunctionalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _FunctionalBlock()

    def forward(self, x):
        return (self.block(x) + self.block(x)).square().mean()


class _TiedEmbedNet(nn.Module):
    def __init__(self, embed_first: bool):
        super().__init__()
        if embed_first:
            self.embed_tokens = nn.Embedding(16, 8)
            self.lm_head = nn.Linear(8, 16, bias=False)
            self.lm_head.weight = self.embed_tokens.weight
        else:
            self.lm_head = nn.Linear(8, 16, bias=False)
            self.embed_tokens = nn.Embedding(16, 8)
            self.embed_tokens.weight = self.lm_head.weight

    def forward(self, ids):
        return self.lm_head(self.embed_tokens(ids).float()).square().mean()


class _ReentrantSharedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(8, 8, bias=False)
        self.other = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        h = self.shared(x)
        h_ckpt = checkpoint(self.shared, h, use_reentrant=True)
        return (h_ckpt + self.other(h)).square().mean()


class _AsymmetricNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)]
        )

    def forward(self, rank: int):
        dev = self.layers[0].weight.device
        a = self.layers[0](torch.full((2, 8), 4.0, device=dev))
        if rank == 1:
            a = a + self.layers[0](torch.full((2, 8), 10.0, device=dev))
        b = self.layers[1](torch.full((2, 8), 2.0, device=dev))
        return (a + b).square().mean()


class _RootDetachNet(nn.Module):
    """Root module itself is the dedicated hook boundary and reads w on a detach path."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(8, 8))

    def forward(self, a, b):
        y_stop = b @ self.w.detach()
        y_main = a @ self.w
        return (y_main * 2.0).sum() + y_stop.square().mean()


def _wrap(model, mesh, mode, predicate, hook_boundary_predicate=None):
    ref = copy.deepcopy(model)
    kw = dict(predicate=predicate, process_group_policy="shared")
    if hook_boundary_predicate is not None:
        kw["hook_boundary_predicate"] = hook_boundary_predicate
    if mode in ("z3", "z2"):
        z3 = mode == "z3"
        dmuon.dedicate_params(model, mesh, reshard_after_forward=z3, **kw)
        fsdp.fully_shard(model, mesh=mesh, reshard_after_forward=z3)
    elif mode == "ddp":
        dmuon.dedicate_params_ddp(model, mesh, **kw)
        dmuon.replicate(model, mesh=mesh)
    else:
        raise ValueError(mode)
    return ref


def _assert_dedicated_grads_match(model, ref, world, device):
    """Compare owner ``_reduced_grad`` with reference DP-averaged grads on all ranks."""
    dmuon.wait_all_reduces(model)
    fqns = {id(m): n for n, m in model.named_modules()}
    ref_named_modules = dict(ref.named_modules())

    ref_avg = {}
    for p in ref.parameters():
        if id(p) not in ref_avg and p.grad is not None:
            g = p.grad.detach().clone().float()
            dist.all_reduce(g, op=dist.ReduceOp.AVG)
            ref_avg[id(p)] = g

    seen = set()
    for state in model._dedicated_comm_ctx.all_states:
        for dp in state.group.params:
            if id(dp) in seen:
                continue
            seen.add(id(dp))
            mname = fqns[id(dp.module)]
            param_name = dp.param_name
            ref_mod = ref_named_modules.get(mname)
            rp = ref_mod._parameters.get(param_name) if ref_mod is not None else None
            expected = ref_avg.get(id(rp)) if rp is not None else None

            shape = tuple(dp._reduced_grad.shape) if dp._reduced_grad is not None else (
                tuple(expected.shape) if expected is not None else tuple(dp._orig_size)
            )
            dtype = torch.float32
            buf = torch.zeros(shape, dtype=dtype, device=device)
            present = torch.tensor(
                [1 if dp._reduced_grad is not None else 0], dtype=torch.int64, device=device
            )
            if dp.is_owner and dp._reduced_grad is not None:
                buf.copy_(dp._reduced_grad.float())
            # Single-owner reduce-to-owner means at most one rank per DP group contributes.
            dist.all_reduce(present, op=dist.ReduceOp.MAX)
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            if expected is not None:
                assert present.item() == 1, f"{mname}.{param_name}: _reduced_grad missing (dropped grad)"
                torch.testing.assert_close(buf, expected, rtol=1e-4, atol=1e-5)

    for dp in dmuon.get_dedicated_params(model):
        assert dp._accumulated_grad is None, "_accumulated_grad left unmerged after sync pass"


def _assert_all_resharded(model):
    groups = {id(st.group): st.group for st in model._dedicated_comm_ctx.all_states}.values()
    for group in groups:
        assert not group._is_unsharded, f"unsharded group leaked after step: {getattr(group, '_debug_name', '')}"


def _run_cases(rank, world, mesh, device):
    # 1. Multi-call shared layer under no_sync gradient accumulation + final sync.
    for mode in ("z3", "z2", "ddp"):
        torch.manual_seed(7)
        model = _SharedGasNet().to(device)
        ref = _wrap(model, mesh, mode, lambda n, _p: "layers" in n)
        torch.manual_seed(100 + rank)
        batches = [torch.randn(2, 8, device=device) * (i + 1) for i in range(6)]
        with dmuon.no_sync(model):
            for x in batches[:5]:
                model(x).backward()
        model(batches[5]).backward()
        for x in batches:
            ref(x).backward()
        _assert_dedicated_grads_match(model, ref, world, device)
        if mode == "z3":
            _assert_all_resharded(model)

    # 2. Multi-forward single backward (fails on upstream main with dropped _reduced_grad).
    for mode in ("z3", "z2", "ddp"):
        torch.manual_seed(11)
        model = _MultiFwdNet().to(device)
        ref = _wrap(model, mesh, mode, lambda n, p: p.ndim == 2)
        x1 = torch.randn(2, 8, device=device, requires_grad=True)
        x2 = torch.randn(2, 8, device=device, requires_grad=True)
        x1r = x1.detach().clone().requires_grad_(True)
        x2r = x2.detach().clone().requires_grad_(True)
        (model(x1) + model(x2)).backward()
        (ref(x1r) + ref(x2r)).backward()
        _assert_dedicated_grads_match(model, ref, world, device)
        if mode == "z3":
            _assert_all_resharded(model)

    # 3. Tied embeddings across supported forward orderings.
    tied_cases = [
        ("z3", True),
        ("z3", False),
        ("z2", True),
        ("ddp", True),
        ("ddp", False),
    ]
    for mode, embed_first in tied_cases:
        torch.manual_seed(7)
        model = _TiedEmbedNet(embed_first).to(device)
        ref = _wrap(model, mesh, mode, lambda _n, _p: True)
        ids = torch.arange(4, dtype=torch.long, device=device) + rank * 4
        loss = model(ids)
        rloss = ref(ids)
        loss.backward()
        rloss.backward()
        assert abs(float(loss.detach() - rloss.detach())) < 1e-5
        _assert_dedicated_grads_match(model, ref, world, device)
        if mode == "z3":
            _assert_all_resharded(model)

    # 4. Direct functional F.linear weight reuse inside the hooked module boundary.
    for mode in ("z3", "z2", "ddp"):
        torch.manual_seed(5)
        model = _FunctionalNet().to(device)
        ref = _wrap(model, mesh, mode, lambda _n, _p: True)
        x = torch.randn(2, 8, device=device)
        xr = x.detach().clone()
        model(x).backward()
        ref(xr).backward()
        _assert_dedicated_grads_match(model, ref, world, device)

    # 5. Shared module used both normally and inside reentrant activation checkpoint.
    for mode in ("z3", "z2", "ddp"):
        torch.manual_seed(7)
        model = _ReentrantSharedNet().to(device)
        ref = _wrap(
            model,
            mesh,
            mode,
            lambda n, p: "weight" in n and p.ndim == 2,
            hook_boundary_predicate=lambda m, _m=model: m in (_m.shared, _m.other),
        )
        x = torch.randn(2, 8, device=device)
        xr = x.detach().clone()
        model(x).backward()
        ref(xr).backward()
        _assert_dedicated_grads_match(model, ref, world, device)
        if mode == "z3":
            _assert_all_resharded(model)

    # 6. Input-only autograd.grad inside no_sync must not flush no_sync accumulators,
    #    and the subsequent real backward must merge and reduce exact gradients.
    for mode in ("z3", "z2", "ddp"):
        torch.manual_seed(7)
        model = _SharedGasNet().to(device)
        ref = _wrap(model, mesh, mode, lambda n, _p: "layers" in n)
        x = torch.randn(2, 8, device=device, requires_grad=True)
        xr = x.detach().clone().requires_grad_(True)
        with dmuon.no_sync(model):
            loss = model(x)
            gx = torch.autograd.grad(loss, x, retain_graph=True)[0]
            assert gx is not None
        with dmuon.no_sync(model):
            model(x).backward()
        ref(xr).backward()
        model(x).backward()
        ref(xr).backward()
        _assert_dedicated_grads_match(model, ref, world, device)
        if mode == "z3":
            _assert_all_resharded(model)

    # 7. Cross-rank asymmetric call counts on modes that allow rank-divergent calls (DDP, Z2).
    for mode in ("z2", "ddp"):
        torch.manual_seed(7)
        model = _AsymmetricNet().to(device)
        ref = _wrap(model, mesh, mode, lambda n, _p: "weight" in n)
        loss = model(rank)
        rloss = ref(rank)
        loss.backward()
        rloss.backward()
        _assert_dedicated_grads_match(model, ref, world, device)

    # 8. Root-boundary module with a weight-reading branch that produces no w.grad
    #    (guards against premature reshard on post-accumulate alone).
    for mode in ("z3", "z2"):
        torch.manual_seed(0)
        model = _RootDetachNet().to(device)
        ref = _wrap(model, mesh, mode, lambda _n, _p: True)
        a = torch.randn(2, 8, device=device, requires_grad=True)
        b = torch.randn(2, 8, device=device, requires_grad=True)
        ar = a.detach().clone().requires_grad_(True)
        br = b.detach().clone().requires_grad_(True)
        model(a, b).backward()
        ref(ar, br).backward()
        _assert_dedicated_grads_match(model, ref, world, device)
        assert b.grad is not None
        torch.testing.assert_close(b.grad, br.grad, rtol=1e-4, atol=1e-5)
        if mode == "z3":
            _assert_all_resharded(model)

    dist.barrier()


def _worker(rank, world, store_path, backend, device_type):
    if device_type == "cuda":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        mesh_type = "cuda"
    elif device_type == "npu":
        torch.npu.set_device(rank)
        device = torch.device("npu", rank)
        mesh_type = "npu"
    else:
        import dmuon._backends.ddp.group as ddp_g
        from tests.distributed.test_matrix_layout_owner import (
            Stream,
            synchronous_cpu_runtime,
        )
        synchronous_cpu_runtime()
        Stream.synchronize = lambda _s: None
        ddp_g.get_device_module = dmuon._core.comm.get_device_module
        device = torch.device("cpu")
        mesh_type = "cpu"

    store = dist.FileStore(store_path, world) if store_path is not None else None
    dist.init_process_group(backend, store=store, rank=rank, world_size=world)
    try:
        mesh = device_mesh.init_device_mesh(mesh_type, (world,))
        _run_cases(rank, world, mesh, device)
    finally:
        dist.destroy_process_group()


def test_shared_param_grad_readiness():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        world = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ["RANK"])
        if cuda_is_available():
            _worker(rank, world, None, "nccl", "cuda")
        elif getattr(torch, "npu", None) is not None and torch.npu.is_available():
            _worker(rank, world, None, "hccl", "npu")
        else:
            _worker(rank, world, None, "gloo", "cpu")
        return

    with tempfile.TemporaryDirectory() as td:
        store_path = os.path.join(td, "store")
        if cuda_is_available():
            mp.spawn(_worker, args=(2, store_path, "nccl", "cuda"), nprocs=2, join=True)
        elif getattr(torch, "npu", None) is not None and torch.npu.is_available():
            mp.spawn(_worker, args=(2, store_path, "hccl", "npu"), nprocs=2, join=True)
        else:
            mp.spawn(_worker, args=(2, store_path, "gloo", "cpu"), nprocs=2, join=True)


if __name__ == "__main__":
    test_shared_param_grad_readiness()
