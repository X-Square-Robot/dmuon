import copy
import os
import sys
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import device_mesh, fsdp
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import dmuon
from dmuon._core.device import cuda_is_available


class _SharedGasNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False)])
        self.ln = nn.LayerNorm(8)
        self.head = nn.Linear(8, 4, bias=False)

    def forward(self, x):
        return self.head(self.ln(self.layers[0](self.layers[0](x)))).sum()


class _SharedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)

    def forward(self, h):
        return F.linear(h, self.proj.weight) + F.linear(h, self.proj.weight)


class _TiedNet(nn.Module):
    def __init__(self, embed_first: bool):
        super().__init__()
        if embed_first:
            self.embed_tokens = nn.Embedding(16, 8)
            self.block = _SharedBlock()
            self.lm_head = nn.Linear(8, 16, bias=False)
            self.lm_head.weight = self.embed_tokens.weight
        else:
            self.lm_head = nn.Linear(8, 16, bias=False)
            self.block = _SharedBlock()
            self.embed_tokens = nn.Embedding(16, 8)
            self.embed_tokens.weight = self.lm_head.weight

    def forward(self, ids):
        return self.lm_head(self.block(self.embed_tokens(ids).float())).sum()


class _AsymmetricNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)])

    def forward(self, rank: int):
        dev = self.layers[0].weight.device
        c8, c10, c4 = (torch.full((1, 8), v, device=dev) for v in (8.0, 10.0, 4.0))
        a = self.layers[0](c8) if rank == 0 else self.layers[0](c10) + self.layers[0](c10)
        return a + self.layers[1](c4)


def _wrap(model, mesh, mode, **kwargs):
    ref = copy.deepcopy(model)
    if mode in ("z3", "z2"):
        z3 = mode == "z3"
        dmuon.dedicate_params(
            model, mesh, reshard_after_forward=z3, process_group_policy="shared", **kwargs
        )
        fsdp.fully_shard(model, mesh=mesh, reshard_after_forward=z3)
    else:
        dmuon.dedicate_params_ddp(model, mesh, process_group_policy="shared", **kwargs)
        dmuon.replicate(model, mesh=mesh)
    return ref


def _assert_grads(model, ref):
    dmuon.wait_all_reduces(model)
    for p in ref.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
    ref_grads = {n: p.grad for n, p in ref.named_parameters()}
    fqns = {id(m): n for n, m in model.named_modules()}
    for dp in dmuon.get_dedicated_params(model):
        if dp.is_owner:
            fqn = f"{fqns[id(dp.module)]}.{dp.param_name}".lstrip(".")
            tol = 2e-2 if dp._reduced_grad.dtype == torch.bfloat16 else 1e-5
            torch.testing.assert_close(
                dp._reduced_grad.float(), ref_grads[fqn].float(), rtol=tol, atol=tol
            )
    for n, p in model.named_parameters():
        if getattr(p, "_dedicated_owner_rank", None) is None and p.grad is not None:
            g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
            torch.testing.assert_close(g.float(), ref_grads[n].float(), rtol=1e-5, atol=1e-5)


def _run_cases(rank, device, mesh):
    for mode in ("z3", "z2", "ddp"):
        torch.manual_seed(7)
        model = _SharedGasNet().to(device)
        ref = _wrap(model, mesh, mode, predicate=lambda n, _: "layers" in n)
        torch.manual_seed(100 + rank)
        batches = [torch.randn(2, 8, device=device) * (i + 1) for i in range(6)]
        with dmuon.no_sync(model):
            for x in batches[:5]:
                model(x).backward()
        model(batches[5]).backward()
        for x in batches:
            ref(x).backward()
        _assert_grads(model, ref)

    for mode, alias_first in (("z3", True), ("z2", True), ("ddp", True), ("ddp", False)):
        torch.manual_seed(7)
        model = _TiedNet(embed_first=not alias_first).to(device)
        policy_fn = (
            None
            if alias_first
            else lambda n, _: (
                {"param_dtype": torch.bfloat16, "cast_forward_inputs": True}
                if "embed" in n or "lm_head" in n
                else {}
            )
        )
        ref = _wrap(
            model,
            mesh,
            mode,
            predicate=lambda _n, _p: True,
            hook_boundary_predicate=lambda mod, _m=model: mod
            in (_m.block, _m.embed_tokens, _m.lm_head),
            param_policy_fn=policy_fn,
        )
        seen = []
        if not alias_first:
            ref.embed_tokens.to(torch.bfloat16)
            model.lm_head.register_forward_pre_hook(
                lambda mod, inp: (seen.append(inp[0].dtype) or (inp[0].to(mod.weight.dtype),))
            )
            ref.lm_head.register_forward_pre_hook(lambda mod, inp: (inp[0].to(mod.weight.dtype),))
        ids = torch.arange(4, device=device) + rank * 4
        model(ids).backward()
        ref(ids).backward()
        _assert_grads(model, ref)
        if not alias_first:
            assert seen == [torch.float32]

    for mode in ("z3", "ddp"):
        torch.manual_seed(7)
        model = nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 4, bias=False)).to(device)
        x = torch.randn(2, 8, device=device, requires_grad=True)
        _wrap(model, mesh, mode, predicate=lambda n, _: "0." in n)
        opt = dmuon.Muon(model, lr=0.01, first_step_progress_log=False)
        with dmuon.no_sync(model):
            loss = model(x).sum()
            assert torch.autograd.grad(loss, x, retain_graph=True)[0] is not None
            for dp in dmuon.get_dedicated_params(model):
                assert dp._accumulated_grad is None and dp._reduced_grad is None
            loss.backward()
        opt.zero_grad()
        for dp in dmuon.get_dedicated_params(model):
            assert dp._accumulated_grad is None and dp._reduced_grad is None
            for leaf in (getattr(dp, "_unsharded_param", None), getattr(dp, "_orig_param", None)):
                assert leaf is None or leaf.grad is None

    for mode in ("ddp", "z2"):
        torch.manual_seed(7)
        model = _AsymmetricNet().to(device)
        _wrap(model, mesh, mode, predicate=lambda n, _: "weight" in n)
        model(rank).sum().backward()
        dmuon.wait_all_reduces(model)
        for dp in dmuon.get_dedicated_params(model):
            if dp.is_owner:
                val = 14.0 if dp.module is model.layers[0] else 4.0
                torch.testing.assert_close(dp._reduced_grad, torch.full_like(dp._reduced_grad, val))

    class _CkptDdpNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(
                [nn.Sequential(nn.Linear(8, 8, bias=False), nn.LayerNorm(8)) for _ in range(3)]
            )

        def forward(self, x):
            for blk in self.blocks:
                x = checkpoint(blk, x, use_reentrant=True)
            return x.sum()

    torch.manual_seed(7)
    ckpt_m = _CkptDdpNet().to(device)
    ckpt_ref = _wrap(ckpt_m, mesh, "ddp", predicate=lambda n, p: p.ndim == 2)
    flushes, orig_flush = 0, ckpt_m._replicated_group._flush

    def _counted_flush():
        nonlocal flushes
        flushes += 1
        orig_flush()

    ckpt_m._replicated_group._flush = _counted_flush
    xc = torch.randn(2, 8, device=device, requires_grad=True) + rank
    ckpt_m(xc).backward()
    ckpt_ref(xc.detach().clone().requires_grad_(True)).backward()
    assert flushes == 1
    _assert_grads(ckpt_m, ckpt_ref)
    dist.barrier()


def _worker(rank, world, store_path):
    if cuda_is_available():
        torch.cuda.set_device(rank)
        backend, device, mesh_type = "nccl", torch.device("cuda", rank), "cuda"
    elif getattr(torch, "npu", None) is not None and torch.npu.is_available():
        torch.npu.set_device(rank)
        backend, device, mesh_type = "hccl", torch.device("npu", rank), "npu"
    else:
        import dmuon._backends.ddp.group as ddp_g
        from tests.distributed.test_matrix_layout_owner import Stream, synchronous_cpu_runtime

        synchronous_cpu_runtime()
        Stream.synchronize = lambda _s: None
        ddp_g.get_device_module = dmuon._core.comm.get_device_module
        backend, device, mesh_type = "gloo", torch.device("cpu"), "cpu"

    store = None if store_path is None else dist.FileStore(store_path, world)
    dist.init_process_group(backend, store=store, rank=rank, world_size=world)
    try:
        _run_cases(rank, device, device_mesh.init_device_mesh(mesh_type, (world,)))
    finally:
        dist.destroy_process_group()


def test_shared_param_grad_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return _worker(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), None)
    with TemporaryDirectory() as td:
        mp.spawn(_worker, args=(2, os.path.join(td, "store")), nprocs=2, join=True)


if __name__ == "__main__":
    test_shared_param_grad_distributed()
